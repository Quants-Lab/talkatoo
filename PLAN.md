# Speech training on one GPU

Can a model learn when to speak and when to yield from two synchronized audio tracks? This pilot would compare the released 413M-parameter Caramel-1 model, a version adapted to a small corpus and a separate 116M model trained from random weights. A 538M model is a later option if the smaller runs improve on unseen calls.

The [desktop app](README.md) already runs Caramel-1 and Haru-4B. See the [replay results](README.md#reference-results) for a test with synthesized speech. The training measurements below use random inputs. Training on real conversations remains a proposal.

The [tool use study](DUPLEX-BUDGET.md) adds transcription and action prediction. Those additions raise the model sizes to 124M and 426M.

## What to test

Start with one English-speaking caller wearing headphones. When the caller says “I went to …” and pauses, the model should wait. If the caller interrupts with “wait, I meant Tuesday,” measure both how fast it stops speaking and whether it understands the correction.

[Block](https://block.xyz/dessa) reports training Dessa on speech alone, from scratch, on one GB200 NVL72 rack. That rack contains [72 Blackwell GPUs](https://www.nvidia.com/en-us/data-center/gb200-nvl72/). The announcement leaves the parameter count, hours of speech and training time unspecified. Those gaps prevent a direct cost comparison.

[Caramel-1](https://github.com/naklecha/caramel) provides a reproducible starting point. Its author reports 5,743 hours of two-person speech and 5,812 hours of solo speech after processing, with frequent incoherence even at that scale. Score timing, intelligibility and relevance separately.

The proposed conversation network takes speech tokens as input and predicts more speech tokens. It can start from random weights without a transcript. The [Mimi codec](https://github.com/kyutai-labs/moshi) that converts the audio to tokens is pretrained and uses knowledge from WavLM. Training a codec from scratch would be a separate project.

## Measured capacity

The tests ran on native Windows 11 Home with a Core i9-14900K, 64 GB of RAM, an RTX 4080 SUPER (16,376 MiB) and NVIDIA driver 621.14. About 12.1 GiB of GPU memory was free. The PyTorch allocator limit was 10.5 GiB.

[probe.py](probe.py) uses the [pinned Caramel model](https://github.com/naklecha/caramel/blob/84a9271d265841543287d4044d7ef80991a2b003/model.py) with random weights and tokens. Each optimizer update includes forward and backward passes, gradient clipping and fused AdamW. The model uses FP32 parameters and BF16 autocast. Accumulation is the number of windows processed before one update.

| Parameters | Window | Accumulation | Peak allocated | Training frames/s | Generation p95 per 80 ms frame |
|---|---:|---:|---:|---:|---:|
| 116M | 60 s | 1 | 2.27 GiB | 18,438 | 23.7 ms |
| 116M | 60 s | 4 | 2.70 GiB | 22,111 | — |
| 413M | 60 s | 1 | 7.05 GiB | 8,989 | 32.2 ms |
| **413M** | **60 s** | **4** | **8.61 GiB** | **11,654** | — |
| 413M | 120 s | 1 | 8.69 GiB | 11,914 | — |
| 538M | 60 s | 1 | 8.92 GiB | 7,119 | 35.8 ms |
| 538M | 60 s | 4 | 10.26 GiB before failure | Hit cap | — |
| 538M | 32 s | 4 | 10.05 GiB | 6,286 | — |

All 100 timed generation steps for the 413M model finished within 80 ms. The 95th percentile (p95) measures model computation in eager PyTorch with a preallocated cache. Microphone capture, audio coding, buffering and playback add time to a live call. A dash marks a skipped generation test.

The [measurement log](measurements.json) records 15 to 30 timed updates per successful training test. The failed 538M run hit the chosen allocator limit. The 32-second run reserved 10.44 GiB, close to that same limit.

## Prepare the experiment

1. **Keep both voices on the same clock.** Use two 24 kHz mono tracks. With Caramel’s settings, [Mimi](https://huggingface.co/kyutai/mimi) converts every 1,920 samples per track into eight indices at 12.5 frames/s. Preserve breaths, silence and overlap. Trimming the tracks separately would destroy their alignment.
2. **Predict one side at a time.** The temporal transformer sees both streams’ history. The depth transformer predicts eight codes for the next frame. Delay the acoustic codes by one frame. For peer dialogue, repeat with the speakers swapped. Mask padding and missing channels. Verify that changing future audio cannot alter earlier predictions.
3. **Cache the codes.** Encode once, then unload Mimi. Store aligned 16-column `uint16` arrays and a clip index for each split. Record the source, license, codec revision, speaker IDs, sample counts and exclusions. Reuse the same splits and codes across model sizes.
4. **Test continuous audio.** Keep accepting input while generating speech. Log timestamps at capture, encode, generation, decode and playback. Clear the app’s turn control when scoring learned behavior. Otherwise the detector can make an unresponsive model appear to yield. Test beyond the 3,000-frame cache limit (four minutes). [engine.py](engine.py) retains the most recent half of the context at each rollover.

The [upstream generator](https://github.com/naklecha/caramel/blob/84a9271d265841543287d4044d7ef80991a2b003/generate.py) provides an offline reference. The [upstream trainer](https://github.com/naklecha/caramel/blob/84a9271d265841543287d4044d7ef80991a2b003/train.py) defaults to 24,000 frames per GPU and compilation. The repository includes the model and generator. The training loop for this pilot still needs to be built.

Start with 750 frames per window and four accumulation steps in eager mode. Divide the loss by four. Keep validation batches small. For adaptation, load the released weights into a matching FP32 model, enable training and create a fresh optimizer. To resume an interrupted run, restore a checkpoint with optimizer state through CPU memory.

## Proposed two-week pilot

This schedule assumes one engineer and access to suitable sample recordings. Larger collections may require a separate agreement.

| When | Experiment | What to check |
|---|---|---|
| Days 1–2 | Reconstruct ten clips through Mimi. Save ten continuations from the [released Caramel weights](https://huggingface.co/naklecha/caramel-1) and time each stage. | Check audio quality, dropped channels and clock drift. |
| Days 3–4 | Repeat the replay and run a headset session with hesitations, interruptions and corrections. | Check for continuous playback through a cache rollover. Profile the codec and queue if the model falls behind. |
| Days 5–6 | Split the five-hour sample. Overfit one minute, check causal masking and restore a saved checkpoint. Time 1,000 updates on real batches. | Stop if loss stays flat, output collapses to silence or the resumed run changes unexpectedly. Use measured throughput to revise the budget. |
| Days 7–9 | Compare the untouched and adapted 413M models with a 116M model trained from scratch. Use the same prompts and include failures in the scorecard. | Check for gains on unseen calls. Five hours can test the training loop, but gives little evidence about general conversation quality. |
| Day 10 | Run a ten-minute headset session and score samples without identifying the model. | If timing improves but answers miss the point, compare against Haru before scaling. |

For 413M adaptation, compare learning rates of 0.000003 and 0.00001 over at most three passes each. For 116M training, try 0.0002 with warmup, cosine decay and gradient clipping at 1. Validate every quarter pass and keep the best checkpoint. Run the 1,000-update speed test separately to avoid training too long on a small sample.

The 116M and 538M versions have different dimensions from the 413M checkpoint. They cannot load its weights directly.

## Candidate data

| Scale | Candidate source | Purpose |
|---|---|---|
| 5 hours | [DataHive open sample](https://huggingface.co/datasets/datahiveai/en-us-conversations-sample), 36 calls, CC BY 4.0 | Verify alignment, training and replay. Check for redaction tones. |
| 8.92 hours | [Open Yap sample](https://huggingface.co/datasets/TheAgenticDataCompany/open-yap-1k), 16 conversations, CC BY 4.0 | Independent test of generalization to another recording setup. Keep it out of training. |
| 100 hours | Full DataHive set, by request, or recordings from consenting participants | First useful comparison of turn timing before and after adaptation. Exclude any pilot test overlap. |
| 1,000 hours | Full Open Yap corpus, subject to approval and agreement | Scale if held-out scores improve. Respect its restrictions on redistribution and identifiable voice reproduction. Reserve the sample speakers from training. |
| 100–960 hours of solo speech | [LibriSpeech training splits](https://www.openslr.org/12/), CC BY 4.0 | Optional scratch pretraining on speech sounds. Resample from 16 kHz. Use audio only and keep separate from conversation results. |

Split whole calls by connected speaker groups before slicing windows. Aim for 80/10/10 train, validation and test by duration where possible. If a densely connected group prevents that split, use a separate collection for testing and report the limitation. Deduplicate across releases, check channel bleed, exclude corrupted or redacted spans on both tracks, and document attribution. Do not train on Block's demo recordings. Use consented voices for any voice prompts. The larger datasets need separate access requests.

## Follow-up experiments

If more data becomes available in weeks 3–4, compare solo pretraining followed by dialogue with dialogue alone at the same total frame count. Shift the other speaker by five seconds for a control. If timing stays just as good, the model may be ignoring the caller.

Compare the 116M and 413M models from scratch on the same split. Match the number of training frames in one comparison and GPU time in another. Try 538M only if the larger model improves on unseen calls and the learning curve still rises. Start with 60 seconds and one window per update. Test activation checkpointing if memory limits the batch size.

[Haru-4B](https://github.com/higurashi-ai/haru) runs locally and can serve as a separate comparison on the same questions. It starts from Qwen and uses text internally. Its authors caution about factual reliability.

## Runtime and storage estimates

One hour of two-person conversation yields 90,000 target frames when training both directions. With four 750-frame windows per update, that gives about 30 updates per hour per pass. A 100-hour split would yield about 3,000 updates. Padding, excluded spans and partial windows change the total.

The 413M test averaged 11,654 target frames/s across 20 updates. A separate FP32 Mimi test with random weights encoded two simultaneous 20-second noise tracks in 30.24 ms on average, about 661 times real time. The estimates allow for 40–70% of the measured training speed and 100–300 times real time for ingest and encoding. Revisit these assumptions after ten real calls and 1,000 timed updates.

| Training audio | Stereo PCM at 24 kHz, 16-bit | Cached codes | Estimated encode once + three passes, 413M |
|---|---:|---:|---:|
| 5 h | 1.61 GiB | 6.9 MiB | 4–8 min |
| 100 h | 32.2 GiB | 137 MiB | 1.3–2.6 h |
| 1,000 h | 322 GiB | 1.34 GiB | 13–26 h |
| 5,000 h | 1.57 TiB | 6.71 GiB | 63–130 h |

For `H` training hours, `P` passes and sustained throughput `F` target frames/s, GPU hours equal `25 × H × P / F`. Add `H / encoding_speed` once. Each hour costs 345.6 MB of decoded PCM or 1.44 MB of paired uint16 codes. The estimates cover one configuration with clean two-channel data. They exclude obtaining recordings, downloads, speaker separation, evaluation, checkpoint pauses, repeated experiments and mono pretraining. Three passes set a comparison budget and do not guarantee convergence.

Use fast local storage for code, environments, active token caches and checkpoints. Budget about 4.6 GiB per 413M checkpoint with FP32 weights and two Adam moments. Keep two resumable checkpoints and one best export. Source recordings can live on a larger disk and stream into the encoder. Avoid keeping a second decoded copy. If running under WSL, check free space on the Windows drive backing its virtual disk.

## How we decide whether to scale

These are proposed pilot thresholds. Record metrics for the frozen reference and every candidate with the same test split, generation settings and three seeds. Tune sampling on validation only. Include a simple fixed-silence timer as a timing baseline.

| Test | Proposed criterion |
|---|---|
| Real-time processing | During ten minutes, p95 encode + generation + decode below 65 ms per 80 ms frame, fewer than 1% of frames over deadline, no growing queue. Also report microphone-to-playback delay separately. |
| Interruptions | On 20 clear attempts to take the floor, yield in at least 16 within 500 ms of onset. Score acknowledgements such as “mm-hm” separately so the model learns when to keep talking. |
| Hesitation | On 20 unfinished phrases with pauses of 300–800 ms, no more than three premature full replies. Count brief acknowledgements separately. |
| Dependence on the listener | Compare true and shifted partner tracks on held-out speech onsets and codebook-zero loss. Require a repeatable benefit from the correctly aligned track. Report overlap fraction, silence, median turn gap and acknowledgements per minute against human calls. |
| Meaning | Blindly score at least 50 unseen prompts, including corrections, for intelligibility and relevance separately. Count missing replies as failures. Require at least 35 relevant answers before describing the system as a useful conversation demo. Report first audible reply time separately from first relevant words. |

If validation improves while listening tests get worse, examine generated samples, silence bias and sampling settings. If timing improves while meaning stays poor, the result is still a turn-taking experiment. Compare against the pretrained baseline before scaling further.

## Repeat the hardware check

[Install the app environment](README.md#install-the-app) and close Talkatoo. Run these commands in PowerShell from the repository root. No model download, speech or microphone is needed. The probe verifies the two bundled source files before it starts.

```powershell
.\.venv\Scripts\python.exe .\probe.py .\vendor\caramel --frames 750 --steps 30
.\.venv\Scripts\python.exe .\probe.py .\vendor\caramel --frames 750 --steps 20 --accumulate 4 --skip-inference
.\.venv\Scripts\python.exe .\probe.py .\vendor\caramel --small --frames 750 --steps 30
.\.venv\Scripts\python.exe .\probe.py .\vendor\caramel --stretch --frames 750 --steps 30
```

The optional codec test needs Transformers 4.49.0. Install it in a separate environment to avoid changing either app environment.

```powershell
uv venv .\.cache\codec-probe --python 3.11
$codecPython = '.\.cache\codec-probe\Scripts\python.exe'
uv pip install --python $codecPython --index https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128"
uv pip install --python $codecPython "transformers==4.49.0" "numpy==2.2.6" "safetensors==0.8.0"
& $codecPython .\probe.py --codec-only --steps 30
```

The [original runs](measurements.json) include the remaining argument combinations. If other programs use GPU memory, the probe reduces its memory budget and can exit early. It releases the optimizer state before measuring generation.
