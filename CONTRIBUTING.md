# Contributing to Talkatoo

Start from `main`. Keep each pull request focused on one behavior or research question.
Explain how to reproduce the result from a checkout. Anyone should be able to review
the change without access to the project board.

## Choose a test

For a bug, reproduce the failure first. Run the same check after the fix.
Include callers that rely on changed behavior. For example, both models use
the turn detector, so a change to its pause threshold needs both turn checks.

| Change | First check | Follow-up |
| --- | --- | --- |
| Documentation | `python tests/check_links.py` | Verify any changed commands or measurements. |
| Audio buffering or resampling | `python -m unittest discover -s tests -p test_audio_io.py` | Try the affected device path on Windows. |
| Turn detection | `python -m unittest discover -s tests -p test_turns.py` | Run `check_turns.py` once per affected model. |
| Model worker or pipes | `python -m unittest discover -s tests -p test_local_model.py` | Exercise startup, errors and shutdown. Use `check_live.py --model Haru-4B --switch` for model switching. |
| A model's replies | Run `compare.py` for that model with the same seed and input as the baseline. | Listen for a relevant reply and compare timing. Test interruption if turn behavior changed. |
| Training estimates | Recalculate from the saved JSON. | Rerun the affected probe when the workload changes. Keep synthetic results separate from speech evaluations. |

The CPU tests use Python 3.11, NumPy and soxr. They run without a microphone,
model weights or a GPU. In a clean Python environment, run these commands
from the repository root.

```powershell
python -m pip install numpy==2.2.6 soxr==1.2.0
python -m unittest discover -s tests -v
python tests/check_links.py
```

For GPU checks, use the [Windows setup](README.md) and close Talkatoo first.
Run one model at a time. Pick a new output directory on each run. The default
`compare.py` directory contains the tracked baseline measurements.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\test-voice.ps1
.\.venv\Scripts\python.exe .\compare.py --model Haru-4B --folder scratch/run-01
.\.venv\Scripts\python.exe .\check_turns.py --model Haru-4B
```

## Major changes and releases

Run the full regression suite before a release, after changing a contract between
components, or when you cannot isolate the impact. Use the combined revision.

1. Follow the setup guide from a fresh clone and run the CPU checks.
2. Start each model. Run the comparison in guided and free modes, with separate output folders. Run both turn checks.
3. Test two calls per model with `check_live.py --model Haru-4B --switch`. Inspect the gap count even if the script exits successfully. Compare the displayed frame times with the baseline.
4. Run `replay.py --seconds 600` for Caramel. For context changes, also supply a prompt after the four-minute rollover. The default replay speaks only at the start.
5. With a headset, check capture and playback, silence, speaker echo, mute, interruption, restart, switching and shutdown. Record the observed behavior. The automated call test substitutes synthetic input and silences playback.

## Submit the result

Give the tested commit, exact commands, expected behavior, observed results and
any remaining gaps. Explain a flaky result even when the retry passes. Include
the GPU, input, model revision and seed with performance claims. Update the
relevant guide when setup or behavior changes.

Keep credentials, recordings, logs, model weights and local caches out of commits.
Use synthetic fixtures that others can regenerate. Keep license notices with any
third-party source and document changes to vendored code.
