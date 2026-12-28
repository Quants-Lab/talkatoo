"""One GPU process per selected model, using anonymous local pipes only.

The two upstream libraries require incompatible huggingface-hub versions.
Exiting the old process also releases its entire CUDA context on Windows.
"""

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np

BASE = Path(__file__).resolve().parent
MODELS = {"Haru-4B": (".haru-env", 3200), "Caramel-1": (".venv", 1920)}


class LocalModel:
    def __init__(self, name, status=lambda message: None):
        self.name = name
        env, self.frame_samples = MODELS[name]
        self.turns = SimpleNamespace(phase="", permit=False, talking=False)
        self.text = ""
        interpreter = BASE / env / "Scripts/python.exe"
        if not interpreter.exists():
            raise RuntimeError(f"{name} needs {env}. See README.md for setup.")
        status(f"Starting {name}")
        with (BASE / "model.log").open("ab") as log:
            self.proc = subprocess.Popen(
                [str(interpreter), str(Path(__file__).resolve()), name],
                cwd=BASE, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                     "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "0"},
            )
        try:
            while True:
                event = self._event()
                if "device" in event:
                    self.gpu = event["device"]
                    break
                status(event["status"])
        except BaseException:
            self.close()
            raise

    def _event(self):
        raw = self.proc.stdout.readline()
        if not raw:
            raise RuntimeError(f"{self.name} stopped. See model.log for details.")
        event = json.loads(raw)
        if "error" in event:
            raise RuntimeError(event["error"])
        return event

    def _send(self, data):
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        return self._event()

    def reset(self, listen_first=True, seed=None):
        request = json.dumps([listen_first, seed]).encode("ascii")
        self._send(b"R" + request + b"\n")
        self.turns.permit = self.turns.talking = False
        self.text = ""

    def process(self, pcm, muted=False):
        if pcm.shape != (self.frame_samples,) or pcm.dtype != np.float32:
            raise ValueError("Wrong audio block format.")
        event = self._send((b"M" if muted else b"F") + pcm.tobytes())
        self.turns.phase, self.turns.permit, self.turns.talking = event["state"]
        self.text = event.get("text", "")
        data = self.proc.stdout.read(self.frame_samples * 4)
        if len(data) != self.frame_samples * 4:
            raise RuntimeError("Incomplete audio frame from the local engine.")
        return np.frombuffer(data, dtype=np.float32)

    def clear(self):
        self._send(b"C")
        self.text = ""

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait()
        self.proc.stdout.close()
        self.proc.stdin.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def serve(name):
    # Redirect library prints so they cannot corrupt the audio channel.
    wire = sys.stdout.buffer
    source = sys.stdin.buffer
    original = sys.stdout
    sys.stdout = sys.stderr

    def send(event, audio=b""):
        wire.write(json.dumps(event).encode("ascii") + b"\n" + audio)
        wire.flush()

    try:
        import torch
        if name == "Haru-4B":
            from haru_engine import HaruConversation as Engine
        elif name == "Caramel-1":
            from engine import Conversation as Engine
        else:
            raise ValueError("Unknown engine")
        model = Engine(lambda message: send({"status": message}))
        send({"device": torch.cuda.get_device_name()})
        while op := source.read(1):
            if op == b"R":
                listen, seed = json.loads(source.readline())
                if seed is not None:
                    torch.manual_seed(seed)
                if name == "Haru-4B":
                    model.reset(listen, seed=seed)
                else:
                    model.reset(listen)
                torch.cuda.synchronize()
                send({"ready": True})
            elif op == b"C":
                if name == "Haru-4B":
                    model.clear()
                else:
                    model.reset()
                torch.cuda.synchronize()
                send({"cleared": True})
            elif op in (b"F", b"M"):
                data = source.read(model.frame_samples * 4)
                if len(data) != model.frame_samples * 4:
                    break
                pcm = np.frombuffer(data, np.float32).copy()
                out = model.process(pcm, muted=op == b"M")
                t = model.turns
                event = {"state": [t.phase, bool(t.permit), bool(t.talking)]}
                if name == "Haru-4B" and model.text:
                    event["text"] = model.text
                send(event, out.tobytes())
            else:
                raise ValueError("Unknown audio command")
    except BrokenPipeError:
        return
    except Exception as exc:
        import traceback
        traceback.print_exc()
        if "out of memory" in str(exc).lower():
            msg = f"Insufficient free GPU memory for {name}. Close GPU-heavy apps or switch models."
        else:
            msg = f"{name} failed. {str(exc)[:140]} See model.log."
        send({"error": msg})
    finally:
        sys.stdout = original


if __name__ == "__main__":
    serve(sys.argv[1])
