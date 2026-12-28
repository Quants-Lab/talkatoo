"""A single Caramel-1 agent with optional speech-based turn control."""

import os
from pathlib import Path
import sys

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["NO_TORCH_COMPILE"] = "1"

import numpy as np
import torch
from moshi.models.loaders import get_mimi
from turns import Turns

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "vendor" / "caramel"))
from model import load as load_caramel

RATE = 24000
FRAME = 1920


def roll_history(state):
    """Keep the most recent half of the cache in place for graph replay.

    Keys already contain rotary embeddings. Moving them requires the same
    backwards rotation on every key. Values have no positional rotation.
    """
    half = state["ar"].numel() // 2
    c = state["cos"][half]
    s = state["sin"][half]
    for k, v in zip(state["kc"], state["vc"]):
        x, y = k[:, :, half:].float().unflatten(-1, (-1, 2)).unbind(-1)
        k[:, :, :half, 0::2].copy_(x * c + y * s)
        k[:, :, :half, 1::2].copy_(y * c - x * s)
        v[:, :, :half].copy_(v[:, :, half:])
    state["pos"].fill_(half)
    return half


class Conversation:
    frame_samples = FRAME

    @torch.no_grad()
    def __init__(self, status=lambda text: None):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Caramel requires a CUDA GPU with BF16 support.")
        torch.set_num_threads(1)
        status("Loading Caramel-1")
        self.model = load_caramel(str(ROOT / "models" / "caramel-1"), device="cuda")
        cfg = self.model.cfg
        if cfg.delays != [0, 1, 1, 1, 1, 1, 1, 1] * 2 or cfg.context % 2:
            raise ValueError("Unexpected Caramel codebook layout or context.")
        status("Loading Mimi audio codec")
        self.codec = get_mimi(ROOT / "models" / "mimi" / "tokenizer.safetensors",
                              device="cuda", num_codebooks=8)
        if self.codec.sample_rate != RATE or self.codec.frame_rate != RATE / FRAME:
            raise ValueError("Unexpected audio codec rate.")
        # Use actual silence codes on the agent side during listening. The
        # user's stream is still encoded and consumed on every single step.
        silence = torch.zeros((1, 1, 50 * FRAME), device="cuda")
        self.silence = self.codec.encode(silence)[0].long().contiguous()
        self.turns = Turns()
        self.codec.streaming_forever(1)
        self.state = self.model.init_state(1)
        self.input = torch.full((1, 16), cfg.card, device="cuda", dtype=torch.long)
        self.force = torch.full((1, 8), -2, device="cuda", dtype=torch.long)
        self.mic_prev = torch.full((1, 7), cfg.card, device="cuda", dtype=torch.long)
        status("Warming up the GPU")
        # Static inputs, outputs and KV buffers stay alive across all sessions.
        self.graph = None
        if not os.getenv("NO_CUDA_GRAPH"):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(4):
                    self._forward()
            torch.cuda.current_stream().wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.prediction = self._forward()
        self.reset()
        for _ in range(10):
            self.process(np.zeros(FRAME, np.float32))
        self.reset()
        torch.cuda.synchronize()

    def _forward(self):
        return self.model.step(self.state, self.input, self.force, temp=1.1, top_k=50)

    def _sample(self):
        if self.graph is None:
            return self._forward()
        self.graph.replay()
        return self.prediction

    @torch.no_grad()
    def reset(self, listen_first=True):
        self.listen_first = listen_first
        self.turns.reset()
        self.silent_index = 0
        self.codec.reset_streaming()
        for key in ("kc", "vc", "dkc", "dvc"):
            for item in self.state[key]:
                item.zero_()
        self.state["pos"].zero_()
        card = self.model.cfg.card
        self.input.fill_(card)
        self.mic_prev.fill_(card)
        self.force.fill_(-2)
        self.was_muted = False
        # Step zero has no preceding acoustics. Only sample the semantic code.
        if listen_first:
            self.force[:, 0].copy_(self.silence[0, 0])
        self.force[:, 1:].fill_(card)
        self.input[:, :8].copy_(self._sample())
        self.force.fill_(-2)
        self.position = 1

    def next_codes(self, mic, listen_only=False):
        """Interleave the current semantic and previous acoustic codes."""
        if self.position == self.model.cfg.context:
            self.position = roll_history(self.state)
        self.input[:, 8:9].copy_(mic[:, :1])
        self.input[:, 9:].copy_(self.mic_prev)
        self.mic_prev.copy_(mic[:, 1:])
        if listen_only:
            # The current semantic token has not yet been consumed. Replace
            # it too when the user interrupts a reply mid-frame.
            i = self.silent_index
            j = (i + 1) % self.silence.size(1)
            self.input[:, 0].copy_(self.silence[0, i])
            self.force[:, 0].copy_(self.silence[0, j])
            self.force[:, 1:].copy_(self.silence[1:, i])
            self.silent_index = j
        else:
            self.force.fill_(-2)
            self.silent_index = 0
        result = self._sample()
        # The acoustic prediction at t+1 completes the semantic code at t.
        full = torch.cat([self.input[:, :1], result[:, 1:]], dim=1)
        self.input[:, :8].copy_(result)
        self.position += 1
        return full

    @torch.no_grad()
    def process(self, pcm, muted=False):
        if pcm.shape != (FRAME,) or pcm.dtype != np.float32:
            raise ValueError("Expected one 80 ms mono float32 frame at 24 kHz.")
        if self.listen_first and muted and not self.was_muted:
            self.turns.reset()
        self.was_muted = muted
        if muted:
            pcm = np.zeros_like(pcm)
        permit = not self.listen_first or (not muted and self.turns.listen(pcm))
        audio = torch.from_numpy(pcm).to("cuda").reshape(1, 1, FRAME)
        mic = self.codec.encode(audio)[:, :, 0]
        codes = self.next_codes(mic, listen_only=not permit)
        out = self.codec.decode(codes.unsqueeze(-1))[0, 0].float().cpu().numpy()
        if out.shape != (FRAME,) or not np.isfinite(out).all():
            raise RuntimeError("Invalid audio from Mimi.")
        out = np.clip(out, -1, 1)
        return self.turns.output(out) if self.listen_first else out
