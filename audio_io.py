"""Windows audio plumbing. Device callbacks do no GPU work or file I/O."""

from collections import deque
import queue
import threading
import time

import numpy as np
import sounddevice as sd
import soxr

RATE = 24000


def devices():
    """Prefer Windows shared mode and preserve the current system defaults."""
    apis = sd.query_hostapis()
    api = next((a for a in apis if "WASAPI" in a["name"]), apis[0])
    all_devices = sd.query_devices()
    def available(kind):
        matches = [all_devices[i] for i in api["devices"]
                   if all_devices[i][f"max_{kind}_channels"]]
        return sorted(matches, key=lambda d: d["index"] != api[f"default_{kind}_device"])
    return available("input"), available("output")


class Converter:
    """Continuous low-pass filter for 48/24 kHz and SoXR for other rates."""
    def __init__(self, src, dst):
        self.src, self.dst = src, dst
        self.stream = None
        if {src, dst} == {24000, 48000}:
            x = np.arange(-31, 32)
            kernel = np.sinc(x * 0.47) * np.hanning(63)
            self.taps = (kernel / kernel.sum()).astype(np.float32)
            self.tail = np.zeros(62, np.float32)
            self.phase = 0
        elif src != dst:
            self.stream = soxr.ResampleStream(src, dst, 1, quality="LQ")

    def __call__(self, a):
        if self.src == self.dst:
            return a
        if self.stream is not None:
            return self.stream.resample_chunk(a)
        if self.dst > self.src:
            up = np.zeros(len(a) * 2, np.float32)
            up[::2] = a * 2
            a = up
        extended = np.concatenate((self.tail, a))
        self.tail[:] = extended[-62:]
        filtered = np.convolve(extended, self.taps, mode="valid")
        if self.dst < self.src:
            filtered = filtered[self.phase::2]
            self.phase = (self.phase + len(a)) % 2
        return filtered


class Call:
    def __init__(self, source, sink, volume, listen_first=True):
        self.source = source
        self.sink = sink
        self.volume = volume
        self.stop = threading.Event()
        self.muted = False
        self.listen_first = listen_first
        self.activity = "Waiting for your voice" if listen_first else "Free conversation"
        self.caption = ""
        self.cut = False
        self.mic_queue = queue.Queue(maxsize=12)
        self.playback = deque(maxlen=4)
        self.current = np.empty(0, np.float32)
        self.started = False
        self.drops = 0
        self.in_rate = int(source["default_samplerate"])
        self.out_rate = int(sink["default_samplerate"])
        self.to_model = Converter(self.in_rate, RATE)
        self.to_device = Converter(RATE, self.out_rate)
        self.jitter_seconds = .03

    def capture(self, data, frames, timing, status):
        if self.stop.is_set():
            return
        if status:
            self.drops += 1
        mono = (np.zeros(frames, np.float32) if self.muted
                else data.mean(axis=1, dtype=np.float32))
        try:
            self.mic_queue.put_nowait(mono)
        except queue.Full:
            self.drops += 1

    def render(self, out, frames, timing, status):
        out.fill(0)
        if self.stop.is_set():
            return
        if self.listen_first and (self.cut or self.muted):
            self.current = self.current[:0]
            self.playback.clear()
            self.started = False
            self.cut = False
            return
        if status and self.started:
            self.drops += 1
        offset = 0
        while offset < frames:
            if not self.current.size:
                if not self.playback:
                    if self.started:
                        if not self.listen_first or self.activity != "Waiting for your voice":
                            self.drops += 1
                        self.started = False
                    break
                if not self.started:
                    self.current = np.zeros(round(self.jitter_seconds * self.out_rate), np.float32)
                    self.started = True
                else:
                    self.current = self.playback.popleft()
            count = min(len(self.current), frames - offset)
            out[offset:offset + count] = self.current[:count, None] * self.volume
            self.current = self.current[count:]
            offset += count

    def run(self, model, live, levels):
        model.reset(listen_first=self.listen_first)
        frame_samples = model.frame_samples
        # 20 ms mic blocks alternate between six and seven for Haru.
        self.jitter_seconds = .055 if frame_samples == 3200 else .03
        pending = np.empty(0, np.float32)
        with sd.OutputStream(
            device=self.sink["index"], channels=min(2, self.sink["max_output_channels"]),
            samplerate=self.out_rate, dtype="float32", blocksize=round(self.out_rate / 100),
            latency="high", callback=self.render
        ) as output, sd.InputStream(
            device=self.source["index"], channels=min(2, self.source["max_input_channels"]),
            samplerate=self.in_rate, dtype="float32", blocksize=round(self.in_rate / 50),
            latency="high", callback=self.capture
        ) as mic:
            live()
            misses = 0
            while not self.stop.is_set():
                try:
                    packet = self.mic_queue.get(timeout=.15)
                except queue.Empty:
                    misses += 1
                    if misses >= 10:
                        raise RuntimeError("No audio received. Check Windows microphone access.")
                    continue
                misses = 0
                if not mic.active or not output.active:
                    raise RuntimeError("An audio device disconnected. Check both devices.")
                pending = np.concatenate((pending, self.to_model(packet)))
                while pending.size >= frame_samples and not self.stop.is_set():
                    frame, pending = pending[:frame_samples], pending[frame_samples:]
                    if self.muted:
                        frame.fill(0)
                    start = time.perf_counter()
                    was_allowed = model.turns.permit
                    reply = model.process(frame, muted=self.muted)
                    # Only Haru has a parallel output text stream. Keep the
                    # recent fragment in memory only, never the user's speech.
                    if self.listen_first and (model.turns.talking or self.muted):
                        self.caption = ""
                    elif model.text:
                        self.caption = (self.caption + model.text)[-140:]
                    if self.listen_first:
                        self.activity = model.turns.phase
                        if was_allowed and model.turns.talking:
                            self.cut = True
                    ms = (time.perf_counter() - start) * 1000
                    if not self.listen_first or (not self.muted and (was_allowed or model.turns.permit)):
                        if len(self.playback) == self.playback.maxlen:
                            self.drops += 1
                        self.playback.append(self.to_device(reply))
                    else:
                        # Drain any resampler history without starting playback.
                        self.to_device(reply)
                    levels(float(np.sqrt(np.mean(frame**2))),
                           float(np.sqrt(np.mean(reply**2))), ms, self.drops)
