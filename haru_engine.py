"""Streaming Haru-4B engine for Talkatoo's isolated Haru environment."""

import os
from pathlib import Path
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import numpy as np
import torch
from haru import HaruModel, DuplexConfig, DuplexSession, Frame
from haru.audio import load_audio, prepare_reference
from haru.prompt import card_templates, render_card, silence_latent

from turns import Turns

BASE = Path(__file__).resolve().parent
CHECKPOINT = BASE / "models/haru-4b"
VOICE = BASE / "assets/haru-voice.wav"


@torch.no_grad()
def load_haru():
    """Load the pinned BF16 checkpoint without mapping 10 GB into CPU storage."""
    from haru import HaruConfig
    from haru.models.loaders import load_tokenizer
    from safetensors import safe_open
    from transformers.initialization import no_init_weights

    # Allocate the final weights just once. Haru also constructs nonpersistent
    # frequency buffers, which must be initialized on a real device.
    config = HaruConfig.from_file(str(CHECKPOINT / "config.json"))
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"), no_init_weights():
            model = HaruModel(config)
    finally:
        torch.set_default_dtype(previous)

    # The default safetensors mmap loader can hit a Windows access violation
    # with this snapshot. Stream one tensor at a time into the existing storage.
    state = model.state_dict()
    with safe_open(str(CHECKPOINT / "model.safetensors"), framework="pt",
                   device="cpu", backend="pread") as weights:
        if set(weights.keys()) != set(state):
            raise RuntimeError("Unexpected Haru checkpoint keys")
        for key in weights.keys():
            tensor = weights.get_tensor(key)
            dst = state[key]
            if tensor.shape != dst.shape or tensor.dtype != torch.bfloat16:
                raise RuntimeError(f"Incompatible tensor in Haru checkpoint at {key}")
            dst.copy_(tensor)
            del tensor
    model.tokenizer = load_tokenizer(CHECKPOINT)
    return model.eval().requires_grad_(False)


def english_card():
    return render_card({
        "name": "Haru",
        "persona": (
            "Haru is a warm, thoughtful English-speaking conversation partner. "
            "Haru listens closely, answers the other person's actual question directly, "
            "and uses one or two short, natural sentences at a time. "
            "When something is unclear, Haru asks a brief clarifying question."
        ),
        "backchannel": "low",
        "relationship": "Two people getting to know one another.",
        "situation": (
            "A casual one-on-one voice call in English. The other person speaks first. "
            "Haru follows the other person's topic and gives them time to respond."
        ),
    }, card_templates()["templates"]["en"])


class ListeningSession(DuplexSession):
    """Use upstream generation except where the app explicitly holds the floor."""
    hold = True

    def request_reply(self):
        # Give Haru time to take its own turn first. If it stays silent, use
        # the same EOP and one spoken token as its native speak_first prompt.
        self._token = self._stream_ids[1:2]
        self._force_text = 1

    def _emit(self, hidden, started):
        if not self.hold:
            return super()._emit(hidden, started)
        # Preserve the incoming audio path and LM cache while listening. Feed
        # PAD and actual silence back into both model-side streams. Suppressing
        # only the output waveform would allow an unheard conversation to grow.
        self._token = self._stream_ids[:1]
        self._latent = silence_latent(self.model.codec)[None]
        self._codec.decode(self._latent[None])
        # Native speech frames synchronize when copied to the CPU. Wait here
        # too so fast file replays don't queue up hidden work while listening.
        torch.cuda.current_stream(self.model.device).synchronize()
        self._detokenizer.push(self.pad_id)
        self.index += 1
        return Frame(np.zeros(self.frame_samples, np.float32), self.pad_id, "",
                     self.index-1, time.perf_counter() - started, self.index >= self.config.max_frames)


class HaruConversation:
    frame_samples = 3200

    def __init__(self, status=lambda message: None):
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Haru needs a BF16-capable CUDA device.")
        if not (CHECKPOINT / "model.safetensors").is_file():
            raise RuntimeError("Missing Haru weights. Run fetch_haru.py first.")
        torch.set_num_threads(1)
        status("Loading Haru-4B on the GPU")
        self.model = load_haru()
        if (self.model.config.sample_rate, self.model.config.frame_samples) != (24000, 3200):
            raise ValueError("Unexpected Haru audio configuration")
        self.card = english_card()
        self.voice = prepare_reference(load_audio(VOICE), max_seconds=15) if VOICE.exists() else None
        self.turns = Turns(self.frame_samples, "Haru")
        self.session = None
        status("Warming up Haru’s voice")
        self.reset(listen_first=True, seed=42)
        for _ in range(3):
            self.process(np.zeros(self.frame_samples, np.float32))
        self.reset(listen_first=False, seed=42)
        for _ in range(5):
            self.process(np.zeros(self.frame_samples, np.float32))
        self.clear()
        torch.cuda.synchronize()

    def clear(self):
        self.session = None
        self.turns.reset()
        self.was_muted = False
        self.reply_started = False
        self.text = ""

    def reset(self, listen_first=True, seed=None):
        self.clear()
        self.listen_first = listen_first
        cfg = DuplexConfig(speak_first=False, seed=seed)
        self.session = ListeningSession(self.model, system_prompt=self.card,
                                        reference=self.voice, config=cfg)
        self.session.hold = listen_first
        self.session.start()
        self.done = False

    @torch.no_grad()
    def process(self, pcm, muted=False):
        if self.done:
            raise RuntimeError("Haru reached its one-hour session limit. Start a new call.")
        if pcm.shape != (self.frame_samples,) or pcm.dtype != np.float32:
            raise ValueError("Expected 3,200 mono float32 samples for Haru.")
        if self.listen_first and muted and not self.was_muted:
            self.turns.reset()
        self.was_muted = muted
        if muted:
            pcm = np.zeros_like(pcm)
        if self.listen_first:
            self.session.hold = muted or not self.turns.listen(pcm)
            if self.session.hold:
                self.reply_started = False
            elif self.turns.elapsed == 10 and not self.turns.voiced and not self.reply_started:
                self.session.request_reply()
        frame = self.session.step(pcm)
        self.done = frame.done
        self.text = frame.text
        if frame.token not in (self.session.pad_id, self.session.eop_id):
            self.reply_started = True
        if frame.audio.shape != pcm.shape or not np.isfinite(frame.audio).all():
            raise RuntimeError("Invalid Haru audio frame.")
        return self.turns.output(frame.audio) if self.listen_first else frame.audio
