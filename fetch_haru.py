"""Fetch and verify a pinned Haru-4B snapshot. Resume at completed ranges."""
import concurrent.futures
import hashlib
from pathlib import Path
import subprocess
import time

DEST = Path(__file__).resolve().parent / "models" / "haru-4b"
REV = "8d6e83bcd3701a76fc27a764965665da1df7da78"
URL = f"https://huggingface.co/higurashi-ai/Haru-4B/resolve/{REV}"
FILES = {
    "config.json": (2735, "ff29b2dab25780d33fe1ea8efc3d1364d31e7bef95b0b08514b935305ba2f427"),
    "tokenizer_config.json": (496, "7df4f800f74978c0ede927b5938f137ec112f872059adf76ddb9918f3281668a"),
    "tokenizer.json": (19989325, "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"),
    "model.safetensors": (10540113510, "ad2c3534ef6bd88525e22e5da3ac4fb739368406bf3b1c852cbafbade647c0fa"),
}
BLOCK = 16 * 1024**2


def download(name, size, digest):
    target = DEST / name
    if target.is_file():
        with target.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise RuntimeError(f"Unexpected contents in {target}")
        print("Verified", name, flush=True)
        return
    temp = DEST / (name + ".part")
    marker = DEST / (name + ".ranges")
    saved = set(marker.read_text().splitlines()) if marker.exists() and temp.exists() else set()
    spans = list(range(0, size, BLOCK))
    def fetch(start):
        end = min(start + BLOCK, size) - 1
        offset = start
        for attempt in range(9):
            cmd = ["curl.exe", "-fsSL", "--connect-timeout", "20", "--max-time", "80"]
            if size > BLOCK:
                cmd += ["--range", f"{offset}-{end}"]
            cmd += ["-w", "%{http_code}", f"{URL}/{name}?download=true"]
            proc = subprocess.run(cmd, stdout=subprocess.PIPE)
            data = proc.stdout
            if data[-3:] == b"206" and 0 < len(data)-3 <= end-offset+1 or (
                data[-3:] == b"200" and len(data) == size+3
            ):
                with temp.open("r+b") as f:
                    f.seek(offset)
                    f.write(data[:-3])
                offset += len(data)-3
                if offset == end+1:
                    return start
            time.sleep(attempt+1)
        raise RuntimeError(f"Failed to fetch {name} at {start}")
    temp.touch()
    with temp.open("r+b") as f:
        f.truncate(size)
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool, marker.open("a") as log:
        jobs = [pool.submit(fetch, i) for i in spans if str(i) not in saved]
        for i, future in enumerate(concurrent.futures.as_completed(jobs), 1):
            print(future.result(), file=log, flush=True)
            if i % 20 == 0 or i == len(jobs):
                print(name, len(saved)+i, "/", len(spans), flush=True)
    with temp.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            marker.unlink()
            raise RuntimeError(f"Hash mismatch for {name}. Re-run to retry.")
    temp.rename(target)
    marker.unlink()
    print("Verified", name, flush=True)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    for filename, info in FILES.items():
        download(filename, *info)
