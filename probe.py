"""Bounded, synthetic capacity check for Talkatoo. See PLAN.md for setup."""
import argparse
import gc
import hashlib
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch


REV = "84a9271d265841543287d4044d7ef80991a2b003"
DIGESTS = {
    "model.py": "f514c9a87b6eef2d5c08b4f70d04a9b447c83a3ebbcb63d1d8ac3c8b7b11cc73",
    "kernels.py": "03f0dcdf48848839c9c28ca5fe969f15a2bec6e46fc58a84b6ef5fb59d4474df",
}
GIB = 1024**3


def load_model(source):
    for name, digest in DIGESTS.items():
        data = (source / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise SystemExit(f"Unexpected {name}. Use naklecha/caramel at {REV}.")
    sys.path.insert(0, str(source.resolve()))
    from model import Caramel, Config
    import kernels
    return Caramel, Config, kernels.TRITON


def peaks():
    return {
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / GIB, 3),
        "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / GIB, 3),
    }


def train_probe(model, frames, steps, accumulate):
    # A full optimizer update includes allocating both Adam moments.
    opt = torch.optim.AdamW(model.parameters(), lr=1e-5, fused=True)
    cfg = model.cfg
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps + 3):
        start = time.perf_counter()
        for _micro in range(accumulate):
            seq = torch.randint(cfg.card, (1, frames + 1, cfg.n_q), device="cuda")
            seq[:, 0] = cfg.card
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = model(seq)
            (loss / accumulate).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if not math.isfinite(loss.item()) or not math.isfinite(norm.item()):
            raise RuntimeError("Nonfinite loss or gradient")
        if i >= 3:
            times.append(elapsed)
    return {
        "batch": 1, "frames": frames, "seconds_audio": frames / 12.5,
        "accumulation": accumulate,
        "warmup": 3, "steps": steps,
        "mean_step_ms": round(statistics.mean(times) * 1000, 2),
        "target_frames_per_s": round(frames * accumulate / statistics.mean(times), 1),
        **peaks(),
    }


@torch.inference_mode()
def step_probe(model, n=100):
    # One participant, sampled tokens, fixed-size KV cache, no codec or I/O.
    model.eval().bfloat16()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = model.cfg
    state = model.init_state(1)
    inp = torch.randint(cfg.card, (1, cfg.n_q), device="cuda")
    forced = torch.full((1, cfg.dep_q), -2, device="cuda", dtype=torch.long)
    times = []
    for i in range(n + 10):
        start = time.perf_counter()
        out = model.step(state, inp, forced)
        inp[:, :cfg.dep_q].copy_(out)
        torch.cuda.synchronize()
        if i >= 10:
            times.append(1000 * (time.perf_counter() - start))
    return {
        "samples": n, "warmup": 10, "cache_frames": cfg.context,
        "median_ms": round(statistics.median(times), 2),
        "p95_ms": round(sorted(times)[math.ceil(0.95 * n) - 1], 2),
        "over_80ms": sum(t > 80 for t in times),
        **peaks(),
    }


@torch.inference_mode()
def codec_probe(steps):
    import transformers
    from transformers import MimiConfig, MimiModel

    cfg = MimiConfig(use_cache=False, frame_rate=12.5, num_quantizers=32)
    model = MimiModel(cfg).eval().cuda()
    seconds = 20
    wave = torch.randn(2, 1, seconds * cfg.sampling_rate, device="cuda") * 0.1
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(steps + 3):
        start = time.perf_counter()
        codes = model.encode(wave, num_quantizers=8).audio_codes
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if tuple(codes.shape) != (2, 8, 250):
            raise RuntimeError(f"Unexpected code shape {codes.shape}")
        if i >= 3:
            times.append(elapsed)
    return {
        "transformers": transformers.__version__, "dtype": str(model.dtype),
        "channels": 2, "samples_per_s": cfg.sampling_rate,
        "pair_seconds": seconds, "code_shape": list(codes.shape),
        "warmup": 3, "steps": steps,
        "mean_encode_ms": round(1000 * statistics.mean(times), 2),
        "pair_seconds_per_s": round(seconds / statistics.mean(times), 2),
        **peaks(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", help="Pinned Caramel source directory")
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--small", action="store_true")
    size.add_argument("--stretch", action="store_true")
    size.add_argument("--codec-only", action="store_true")
    parser.add_argument("--frames", type=int, default=256)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--accumulate", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument("--skip-inference", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.frames <= 1500 and 1 <= args.steps <= 100):
        parser.error("Use 1 to 1500 frames and 1 to 100 timed steps.")
    if args.source is None and not args.codec_only:
        parser.error("Pass the Caramel source directory or --codec-only.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("Requires a BF16-capable CUDA device.")
    free = int(subprocess.check_output([
        "nvidia-smi", "-i", "0", "--query-gpu=memory.free", "--format=csv,noheader,nounits"
    ], text=True).strip())
    limit = min(10.5, free / 1024 - 1.5)
    if limit < (4 if args.small or args.codec_only else 8):
        raise SystemExit("Insufficient free VRAM for this probe with desktop headroom.")
    torch.cuda.set_per_process_memory_fraction(
        limit * GIB / torch.cuda.get_device_properties(0).total_memory
    )
    torch.manual_seed(123)
    if args.codec_only:
        print(json.dumps({
            "kind": "synthetic random Mimi weights and noise, encode only",
            "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
            "free_mib": free, "allocator_cap_gib": round(limit, 3),
            "codec": codec_probe(args.steps),
        }, indent=2))
        return 0
    Caramel, Config, triton = load_model(args.source)
    if args.small:
        cfg = Config(dim=640, num_heads=10, num_layers=12, dep_dim=256,
                     dep_heads=4, dep_layers=4)
    elif args.stretch:
        cfg = Config(dim=1152, num_heads=18, num_layers=20)
    else:
        cfg = Config()
    model = Caramel(cfg).cuda()
    result = {
        "kind": "synthetic random weights and tokens, no audio",
        "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
        "source_revision": REV, "triton": triton, "free_mib": free,
        "allocator_cap_gib": round(limit, 3),
        "size": "small" if args.small else "stretch" if args.stretch else "reference",
        "params": sum(p.numel() for p in model.parameters()),
    }
    try:
        result["train"] = train_probe(model, args.frames, args.steps, args.accumulate)
        gc.collect()
        if not args.skip_inference:
            result["eager_step"] = step_probe(model)
    except torch.cuda.OutOfMemoryError:
        result["error"] = "allocator limit or device memory exceeded"
        result.update(peaks())
    print(json.dumps(result, indent=2))
    return int("error" in result)


if __name__ == "__main__":
    sys.exit(main())
