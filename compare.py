"""Feed the same generated test question to both local engines, without mic access."""

import argparse
import json
import time

import numpy as np
import soundfile as sf
import soxr

from local_model import LocalModel, BASE, MODELS


def compare(name, signal, seed, guided, folder):
    start = time.perf_counter()
    with LocalModel(name, print) as model:
        load = time.perf_counter() - start
        n = model.frame_samples
        limit = n / 24
        model.reset(listen_first=guided, seed=seed)
        reply = np.zeros_like(signal)
        ms = []
        states = []
        for i in range(0, len(signal), n):
            start = time.perf_counter()
            reply[i:i+n] = model.process(signal[i:i+n])
            ms.append(1000 * (time.perf_counter() - start))
            state = model.turns.phase if guided else "Free conversation"
            if not states or state != states[-1][1]:
                states.append((round(i / 24000, 3), state))
        model.clear()

    if not np.isfinite(reply).all():
        raise RuntimeError("Nonfinite audio from " + name)
    peak = float(np.max(np.abs(reply)))
    if guided and np.any(reply[:24000]):
        raise RuntimeError("Spoke during silent lead-in")
    # Preserve timing and prevent clipping. Match the RMS of active frames
    # across the two clips so a louder model does not dominate listening.
    def level(x):
        rms = np.sqrt(np.mean(x.reshape(-1, 480)**2, axis=1))
        active = rms[rms > .006]
        gain = .09 / float(np.mean(active)) if len(active) else 1
        return x * min(gain, .9 / max(.001, float(np.max(np.abs(x)))))

    mix = level(signal) + level(reply)
    mix *= min(1., .95 / max(.001, float(np.max(np.abs(mix)))))
    sf.write(folder / f"{name}.wav", mix, 24000)
    result = {
        "model": name, "guided": guided, "seed": seed, "load_s": round(load, 2),
        "frames": len(ms), "budget_ms": round(limit, 2),
        "median_ms": round(float(np.median(ms)), 2),
        "p95_ms": round(float(np.percentile(ms, 95)), 2),
        "missed_frames": int(np.sum(np.array(ms) > limit)),
        "peak_before_level_matching": round(peak, 4),
        "state_changes": states,
    }
    (folder / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result, flush=True)
    return peak > .001


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--folder", type=str, default="samples")
    args = parser.parse_args()
    wave, sr = sf.read(BASE / "scratch/question.wav", dtype="float32")
    wave = soxr.resample(wave, sr, 24000)
    signal = np.zeros(18 * 24000, np.float32)
    signal[24000:24000+len(wave)] = wave
    folder = BASE / args.folder
    folder.mkdir(parents=True, exist_ok=True)
    results = [compare(name, signal, args.seed, not args.free, folder)
               for name in ([args.model] if args.model else MODELS)]
    if not all(results):
        raise SystemExit("At least one model gave no audible response.")
