"""Optional local turn control for the live voice models."""

from collections import deque

import numpy as np
import soxr
import torch
from silero_vad import load_silero_vad


class Speech:
    """Run the bundled CPU detector on 32 ms chunks across audio frames."""
    def __init__(self):
        self.detector = load_silero_vad()
        self.reset()

    def reset(self):
        self.detector.reset_states()
        self.rest = np.empty(0, np.float32)

    @torch.no_grad()
    def score(self, pcm):
        x = np.concatenate((self.rest, soxr.resample(pcm, 24000, 16000, quality="LQ")))
        n = len(x) // 512
        self.rest = x[512*n:].copy()
        return max(self.detector(torch.from_numpy(chunk), 16000).item()
                   for chunk in x[:512*n].reshape(n, 512))


class Turns:
    """One confirmed microphone utterance permits one bounded reply."""
    def __init__(self, samples=1920, name="Caramel"):
        fps = 24000 / samples
        self.name = name
        self.PAUSE = round(.48 * fps)
        self.START_LIMIT = round(4 * fps)
        self.END_PAUSE = round(.72 * fps)
        self.MAX_REPLY = round(8 * fps)
        self.block = samples // 3
        self.user = Speech()
        self.agent = Speech()
        self.recent = deque(maxlen=round(.56 * fps))
        self.reset()

    def reset(self):
        self.user.reset()
        self.agent.reset()
        self.recent.clear()
        self.wait()

    def wait(self):
        self.phase = "Waiting for your voice"
        self.talking = False
        self.permit = False
        self.hits = self.pause = self.elapsed = self.voiced = self.tail = 0
        self.first = None

    def _low_rate(self, x):
        return x[:self.block*3].reshape(-1, 3).mean(axis=1)

    def _echo(self, mic):
        # Reject a close time-shifted copy of recent playback. This is only
        # a guard against feedback, not acoustic echo cancellation.
        if not self.recent:
            return False
        ref = np.concatenate(self.recent)
        if np.max(np.abs(ref)) < .002:
            return False
        # Pre-emphasis reduces false matches between unrelated voiced vowels.
        x = np.diff(self._low_rate(mic))
        ref = np.diff(ref)
        energy = np.dot(x, x)
        if energy < 1e-7:
            return False
        integral = np.cumsum(np.r_[0., ref * ref], dtype=np.float64)
        power = integral[len(x):] - integral[:-len(x)]
        match = np.correlate(ref, x, mode="valid")
        valid = power >= energy / 9
        return np.any(valid & (match**2 > .50**2 * energy * power))

    def listen(self, mic):
        """Decide before generation, so a hidden monologue never enters history."""
        score = self.user.score(mic)
        speech = score >= (.35 if self.talking else .60) and np.max(np.abs(mic)) > .001
        if speech and self._echo(mic):
            speech = False
        self.hits = self.hits + 1 if speech else 0
        if self.hits >= 2 and not self.talking:
            self.talking = True
            self.phase = "Listening"
            self.permit = False
            self.pause = 0
        if self.talking:
            self.pause = 0 if speech else self.pause + 1
            if self.pause >= self.PAUSE:
                self.talking = False
                self.permit = True
                self.phase = f"Waiting for {self.name}"
                self.elapsed = self.voiced = self.tail = 0
                self.first = None
                self.agent.reset()
        return self.permit

    def output(self, pcm):
        if not self.permit:
            self.recent.append(np.zeros(self.block, np.float32))
            return np.zeros_like(pcm)
        self.elapsed += 1
        if self.agent.score(pcm) >= .35 and np.max(np.abs(pcm)) > .002:
            self.phase = f"{self.name} speaking"
            self.voiced += 1
            self.tail = 0
        elif self.voiced:
            self.tail += 1
        if self.voiced and self.first is None:
            self.first = self.elapsed
        if self.first is None:
            expired = self.elapsed >= self.START_LIMIT
        else:
            expired = self.tail >= self.END_PAUSE or self.elapsed - self.first + 1 >= self.MAX_REPLY
        if expired:
            pcm *= np.linspace(1, 0, len(pcm), dtype=np.float32)
            self.wait()
        self.recent.append(self._low_rate(pcm))
        return pcm
