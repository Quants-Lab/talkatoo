# Talkatoo

Talkatoo is a Windows app for comparing two full-duplex voice models, [Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B) and [Caramel-1](https://huggingface.co/naklecha/caramel-1). Both models can listen while speaking. Talkatoo runs one model at a time on your NVIDIA GPU. After setup, calls work offline without an API key.

## Set up a fresh checkout

To [run the CPU tests](CONTRIBUTING.md#choose-a-test), you only need Python 3.11, NumPy and soxr. You can skip the app installation and model downloads.

To install the app, open Windows PowerShell in the repository root. You need Git, [uv](https://docs.astral.sh/uv/), Python 3.11, `curl.exe` and an NVIDIA GPU with BF16 support and a CUDA 12.8-compatible driver. The reference machine had an RTX 4080 SUPER with 16 GB of VRAM and 64 GB of system RAM.

The repository includes source code and measurements. Setup downloads the Python packages and model files. The app and Caramel use `.venv`. Haru runs in `.haru-env` because the two model libraries depend on different versions of Hugging Face Hub.

### Install the app

```powershell
$env:UV_CACHE_DIR = Join-Path (Get-Location) '.cache\uv'
uv venv .venv --python 3.11
uv pip install --python .\.venv\Scripts\python.exe --index https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
```

Install either model below, or both to compare them. Each download script checks the files against pinned SHA-256 hashes. Rerun the same script to resume an interrupted download.

### Install Caramel-1 and the Mimi codec

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\fetch-models.ps1
```

### Install Haru-4B

The Haru weights alone take about 10.54 GB. Run the clone command once per checkout.

```powershell
git clone https://github.com/higurashi-ai/Haru.git vendor/haru
git -C vendor/haru checkout 91b2450779f1afdf1a877d7e3ff08c519ab50995
uv venv .haru-env --python 3.11
uv pip install --python .\.haru-env\Scripts\python.exe --index https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python .\.haru-env\Scripts\python.exe -r .\requirements-haru.txt
.\.venv\Scripts\python.exe .\fetch_haru.py
```

Haru works without a reference voice. To use the same [synthetic voice setup](assets/README.md) as the example run, generate the optional reference locally before launching the app. Git ignores audio files.

```powershell
.\.haru-env\Scripts\python.exe .\make_haru_voice.py
```

## Start a call

1. Double-click **Start Talkatoo.cmd**. Haru loads first if installed. Wait for **Ready · Microphone off**.
2. Check the microphone and output device. Headphones reduce echo. If you use speakers, start at low volume.
3. Leave **Wait for my voice and give one reply at a time** checked. Click **Start conversation**. Ask “What can I make with a few fresh apples?” and pause. Watch for **Listening** and then the model’s reply. Speak again to interrupt.
4. To compare models, click **End conversation**, select the other model and wait for **Ready**. Repeat the question at the same volume and with the same turn settings. Does the answer make sense? How quickly can you interrupt?
5. **Mute** sends silence and cancels a pending reply in the default mode. **End conversation** closes the audio streams and clears the session. Close the app to release GPU memory.

In the default mode, a local voice detector holds the model silent until it hears speech followed by about half a second of quiet. The model has up to four seconds to start speaking. Talkatoo prompts Haru once if it has yet to begin a reply after another 1.33 seconds. Talkatoo returns to listening after a pause or eight seconds from the start of the reply.

To test the model’s own turn timing, clear the checkbox before starting a call. The model may then speak while you are silent.

Haru has an English prompt that encourages short answers. Its generated words appear below the controls and can differ from its spoken audio. Start a fresh call before the one-hour limit. Haru can get facts wrong or ignore instructions. Caramel uses no text prompt and sometimes changes voices or loses the topic.

Talkatoo processes live audio in memory. It does not transcribe the caller, save calls or upload recordings. The files `talkatoo.log` and `model.log` contain diagnostics. The voice generator and replay tools write audio files locally.

## Run the CPU tests

With the app environment installed, run the tests from the repository root. These checks need no voice model downloads.

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Run the comparison without a microphone

Close Talkatoo first. For the full comparison, install both models. The first command uses the Windows speech synthesizer to create the test inputs. Pick a fresh output folder each time to keep past results.

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\test-voice.ps1
.\.venv\Scripts\python.exe .\compare.py --folder scratch/run-01
.\.venv\Scripts\python.exe .\check_turns.py --model Haru-4B
.\.venv\Scripts\python.exe .\check_turns.py --model Caramel-1
.\.venv\Scripts\python.exe .\check_live.py --model Haru-4B --switch
```

- [compare.py](compare.py) runs one model at a time. Listen to `scratch/run-01/Haru-4B.wav` and `scratch/run-01/Caramel-1.wav`. Each file contains the same question and the model’s reply, with levels adjusted for listening. The adjacent JSON files record frame times and speech detector events. Use `--model Caramel-1` for one model or `--free` for native timing. Reusing a folder overwrites results.
- [check_turns.py](check_turns.py) tests silence, background noise, mute, interruption and a single reply with simulated speaker echo.
- [check_live.py](check_live.py) runs two calls per model through the UI. It uses simulated mic input and the Windows playback clock, then zeros the output before it reaches the speakers. Omit `--switch` to test only the selected model. A headset test is still needed to check real capture and room acoustics.
- For a ten-minute Caramel replay, run `.\.venv\Scripts\python.exe .\replay.py --seconds 600`. The file `scratch/test-output.wav` has the prompt on the left and the model on the right.

## Reference results

In one replay with the optional Haru voice reference, turn controls enabled and seed 123, Haru suggested applesauce, pie and crumble. Caramel’s reply wandered off topic. The reply can change between calls. The repository includes timing records for [Haru](samples/Haru-4B.json) and [Caramel](samples/Caramel-1.json).

| RTX 4080 SUPER | Haru-4B | Caramel-1 |
| --- | ---: | ---: |
| Load time in file replay | 9.1 s | 4.9 s |
| Time available per audio frame | 133.3 ms | 80 ms |
| 95th percentile per frame in file replay | 71.0 ms | 13.7 ms |
| 95th percentile per frame in the paced UI test | 72.8 ms | 31.5 ms |
| Gaps reported in two short UI calls | 0 | 0 |

Frame times cover model computation, audio coding and local transfer. The delay a caller hears also includes pauses, device buffering and speech detection.

## Troubleshooting

- **No mic activity.** If the **You** meter stays flat, check hardware mute, the selected input and **Windows Settings → Privacy & security → Microphone → Let desktop apps access your microphone**. If the meter moves but the app keeps waiting for your voice, try a longer sentence closer to the mic.
- **Unexpected replies.** Nearby voices, TV speech or speaker echo can trigger the detector. Use headphones and check that the turn control is on.
- **No playback.** Check the output device and voice volume. Close other apps holding the device in exclusive mode. Relaunch Talkatoo after connecting a new device.
- **Gaps or GPU memory errors.** Close other GPU workloads and reload the model. Compare the displayed frame time with the budget above.
- **Startup failure.** Run `.\.venv\Scripts\python.exe .\talkatoo.py` in PowerShell. For Caramel CUDA graph errors, set `$env:NO_CUDA_GRAPH = '1'` before launching in the same shell. This slows inference.

## Development and credits

See [Contributing](CONTRIBUTING.md) and the [Apache 2.0 license](LICENSE). The [speech training plan](PLAN.md) and [tool use study](DUPLEX-BUDGET.md) describe proposed experiments. The desktop app runs pretrained models.

- [talkatoo.py](talkatoo.py) owns the desktop controls. [audio_io.py](audio_io.py) handles WASAPI, bounded queues and resampling. [turns.py](turns.py) runs [Silero VAD](https://github.com/snakers4/silero-vad) on the CPU.
- [local_model.py](local_model.py) exchanges status and 24 kHz mono audio with a worker over local pipes. Switching models shuts down that worker before loading the next one.
- [haru_engine.py](haru_engine.py) adapts [Higurashi’s Haru-4B](https://huggingface.co/higurashi-ai/Haru-4B/tree/8d6e83bcd3701a76fc27a764965665da1df7da78) to 3,200-sample frames. Haru includes its codec. Its [pinned source](https://github.com/higurashi-ai/Haru/tree/91b2450779f1afdf1a877d7e3ff08c519ab50995) and weights use Apache 2.0. See the upstream [third-party notices](https://github.com/higurashi-ai/Haru/blob/91b2450779f1afdf1a877d7e3ff08c519ab50995/THIRD_PARTY_NOTICES.md).
- [engine.py](engine.py) feeds microphone audio to [naklecha’s Caramel-1](https://huggingface.co/naklecha/caramel-1/tree/3b1fa6db2750654c22229be81e068ffd2dbaa13c) every 80 ms. Acoustic codes lag the semantic code by one frame. At the four-minute context limit, the app keeps two minutes of attention history and adjusts the keys’ rotary positions. The files in `vendor/caramel` are an unchanged subset of the [pinned source](https://github.com/naklecha/caramel/tree/84a9271d265841543287d4044d7ef80991a2b003) under [Apache 2.0](vendor/caramel/LICENSE). The [weights](https://huggingface.co/naklecha/caramel-1) also use Apache 2.0.
- [Kyutai’s Mimi](https://huggingface.co/kyutai/moshiko-pytorch-bf16/tree/2bfc9ae6e89079a5cc7ed2a68436010d91a3d289) provides the unmodified codec weights for Caramel under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Talkatoo uses eight codebooks with [Kyutai’s moshi library](https://github.com/kyutai-labs/moshi).
