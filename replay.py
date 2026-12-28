"""Test the live model path with a WAV file. Never opens an audio device."""

import argparse
import time

import numpy as np
import soundfile as sf
import soxr

from engine import Conversation, FRAME, RATE, ROOT, torch


def replay():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=str, default=ROOT / "scratch/test-input.wav")
    parser.add_argument("--output", type=str, default=ROOT / "scratch/test-output.wav")
    parser.add_argument("--seconds", type=float, default=24)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--free", action="store_true", help="Allow unprompted speech.")
    args = parser.parse_args()
    wave, sample_rate = sf.read(args.input, dtype="float32", always_2d=True)
    signal = soxr.resample(wave.mean(axis=1), sample_rate, RATE)
    n = round(args.seconds * RATE / FRAME)
    if n < 2:
        parser.error("Use at least 0.16 seconds")
    pcm = np.zeros((n, FRAME), np.float32)
    clip = signal[:pcm.size]
    pcm.flat[:len(clip)] = clip
    model = Conversation(print)
    torch.manual_seed(args.seed)
    model.reset(listen_first=not args.free)
    result = np.empty_like(pcm)
    elapsed = []
    for i, frame in enumerate(pcm):
        start = time.perf_counter()
        result[i] = model.process(frame)
        elapsed.append((time.perf_counter() - start) * 1000)
    out = np.column_stack((pcm.ravel(), result.ravel()))
    sf.write(args.output, out, RATE)
    print("Left = test input, right = Caramel-1", args.output)
    print(f"{n} frames, median/p95/max ms", np.round(np.percentile(elapsed, [50,95,100]), 2))
    print("Frames over 80 ms", sum(t > 80 for t in elapsed))
    print("Peak allocated GiB", round(torch.cuda.max_memory_allocated() / 2**30, 2))
    print("Output RMS per second", np.round([
        np.mean(x ** 2) ** .5 for x in np.array_split(result.ravel(), max(1, round(args.seconds)))
    ], 4))
    if np.max(np.abs(result)) < 0.001:
        raise RuntimeError("No audible output. Try another seed or a longer test.")


if __name__ == "__main__":
    replay()
