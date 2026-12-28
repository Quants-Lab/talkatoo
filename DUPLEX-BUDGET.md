# Training a duplex model to use tools

A caller says “Check tomorrow’s weather in Sydney … actually Melbourne.” The model should keep listening during the lookup, discard the Sydney result and report the forecast for Melbourne. “Never mind” should cancel the pending request.

Talkatoo can already run [two pretrained voice models](README.md). Tool use is a proposed experiment. A synthetic test showed that the workstation can update both a 124M and a 426M model. We still need to measure how often either model picks the right tool, preserves the arguments and reports the result accurately.

## Proposed design

Start with a 124M model to check the training loop. Move to 426M if the smaller experiment shows that the model learns from the labels. Both sizes count the local conversation network alone. They exclude the frozen Mimi codec, an optional speech recognizer and any external reasoning model. Neither size is an established minimum for spoken tool use.

1. **Listen and speak.** Every 80 ms, the local model takes in both voices and predicts its own audio, text for each side and one action. The candidate actions are wait, talk, yield, clarify, request a local tool, delegate, cancel and confirm. The app tracks outstanding requests separately so the caller can interrupt.
2. **Choose where to send the request.** Start with a calculator, a clock, a weather simulator and a simulated external model. Compare a verified transcript with one from local speech recognition and one from the duplex model. This helps distinguish a misheard city from an incorrect tool choice.
3. **Run the request in the background.** Check the tool and arguments, assign each request an ID and prevent duplicate execution. Keep credentials outside the model input. Require confirmation before an action changes anything. If a later trial calls an external model, send only the necessary text with the caller’s consent.
4. **Report the current result.** Give the model each result only after it arrives. Suppress cancelled or superseded answers. Change the result while keeping the question fixed and check that the spoken names, dates and numbers change too. Compare with direct speech synthesis to isolate errors in readback.

This design builds on a pretrained audio codec and pairs the audio with text and action labels. [Block’s Dessa](https://block.xyz/dessa) trained on speech alone. Training a new codec would be a separate experiment.

## Measured training capacity

[probe_duplex.py](probe_duplex.py) adds three text matrices and an action classifier to the [Caramel architecture](https://github.com/naklecha/caramel/tree/84a9271d265841543287d4044d7ef80991a2b003). One embedding represents previous assistant text and incoming results. Two classifiers predict the user’s and assistant’s text. Each matrix uses a vocabulary of 4,096 tokens.

At width 1,024 the text matrices add 12,582,912 parameters. The eight-way action classifier adds 8,192. An action such as “local tool” still needs a separate step to identify the tool and supply arguments like “Melbourne” and “tomorrow.”

| Randomly initialized network | Trainable parameters | Allocated / reserved VRAM | Target frames/s |
|---|---:|---:|---:|
| Small | 123,947,392 | 2.82 / 3.00 GiB | 20,956 |
| Main | 425,789,952 | 8.80 / 9.08 GiB | 10,641 |

The [measurement log](duplex-measurements.json) covers 60 timed updates after three warm-ups for each size on a Windows RTX 4080 SUPER. Each update combines four one-minute windows. The test used FP32 weights, BF16 autocast, gradient clipping and fused AdamW.

Random weights and labels exercise forward and backward computation and optimizer updates. The test uses no user audio, saves no checkpoint and calls no API. Live latency and tool accuracy remain unmeasured.

## Estimated time on one GPU

Each row budgets one independent run with three passes. The 124M and 426M models have different shapes, so the 426M run cannot start from the 124M weights. The data volumes are proposed trial sizes.

| Experiment | Single speaker | Natural two-speaker dialogue | Timed assistant scenarios | Optimizer steps | GPU training | Encoding plus training |
|---|---:|---:|---:|---:|---:|---:|
| 124M pipeline check | 0 h | 50 h | 50 h | 6,750 | 23–40 min | 0.7–1.7 h |
| 426M learning curves | 500 h | 400 h | 100 h | 63,000 | 7–12 h | 10–22 h |
| 426M larger research run | 5,000 h | 4,500 h | 500 h | 652,500 | 73–128 h | 106–228 h |

Count each recording once for encoding. Train both speaker directions for natural dialogue and one direction for solo speech and assistant scenarios. Each full optimizer update covers 240 seconds. Short examples need separate contexts when packed together. Padding increases the time per hour of usable audio.

```text
target hours = solo hours + 2 × dialogue hours + assistant hours
training hours = 12.5 × passes × target hours / sustained frames per second
encoding hours = unique audio hours / encoding speed relative to real time
```

The estimates assume 40–70% of measured training speed and 100–300 times real time for encoding, based on the [speech pilot budget](PLAN.md#runtime-and-storage-estimates). Replace those assumptions with measured rates on real data. Allow extra time for access, data preparation, synthesis, alignment, labeling, development, evaluation, checkpoints and repeat runs.

At 10,000 hours, two-channel 24 kHz 16-bit PCM occupies 3.46 TB. Paired 16-bit Mimi codes take about 14.4 GB before text and metadata. Stream recordings from bulk storage and keep the active codes on a fast local disk.

## First 10,000 labeled scenarios

At 18 seconds per window, 10,000 examples take 50 hours. A one-minute average would take about 167 hours. Measure the actual duration before expanding the collection.

Record the request, tool name, argument values, trigger time, corrections, cancellations, result arrival time, returned data and spoken response. Ordinary conversations help with natural timing. The model also needs explicit labels for the cases where it should leave the tools alone.

| Primary behavior | Windows |
|---|---:|
| Direct use of one of three read-only tools | 3,000 |
| Ask the external model for reasoning or multi-step work | 2,000 |
| Ordinary talk, background speech, or no tool needed | 2,500 |
| Ask for missing information or confirmation | 1,000 |
| Interruptions, corrections, cancellations, failures and delayed results | 1,500 |

[EmiliaDuplex](https://huggingface.co/datasets/AmphionLive/EmiliaDuplex) provides synchronized two-channel audio. Its default splits list 30,286 tool-use sessions, 1,074,429 delegation sessions and 915,430 question-and-answer sessions across languages. One session can contain several decisions. The compact edition omits the assistant waveform.

Inspect a small English sample first. Check timestamps, task coverage and assistant voice consistency. Reserve unseen speakers, prompt templates, entities and source calls for evaluation. Include a separate set of consented human recordings to check how well results transfer from synthetic voices.

## How to decide whether to scale

1. Overfit a minute of data. Verify that no prediction can use future speech or a tool result that has yet to arrive. Time 1,000 updates on real batches.
2. Test speech sounds and word alignment first, then timing and overlap. Add tool scenarios while continuing to train on natural conversation. Use the first 100 hours to check that each output learns its assigned task.
3. Evaluate at least 1,000 unseen cases, including at least 300 where no tool is appropriate. Compare with a fixed pause timer and transcript rules using the same tools and backend. Score request selection, execution and spoken results separately.

| Proposed check | Target for the narrow demo |
|---|---|
| Tool and every argument match on fully specified requests | At least 90% |
| Unwanted calls when no tool is appropriate | Under 1% |
| Correct spoken facts when the tool returns a correct result | At least 95% |
| Yield within 500 ms of an explicit interruption | At least 90% |
| Unauthorized, duplicate or stale actions during testing | Zero |

These targets are untested. If accurate transcripts fix routing, improve speech recognition. If the model misreports correct results, improve readback or try a separate speech synthesizer. If timing improves but comprehension stalls, compare against a pretrained language model before increasing the size of the network trained from scratch.

## Published comparisons

- [Caramel-1](https://github.com/naklecha/caramel) used 413M parameters and 11,555 hours of source speech, with repeated training passes. Its author still reports frequent incoherence.
- [A frontend-backend architecture for tool calls](https://arxiv.org/html/2609.19334v1) trained the voice model to signal delegation. A separate backend handled the calls. Its 9B frontend used about 8,500 hours of multi-turn tool examples alongside other training data.
- [AmphionLive](https://arxiv.org/html/2612.13684v1) adapted pretrained text models with separate speech components and retained about 46,500 hours of duplex data. In a 100-call study, the 1.7B, 4B and 9B variants dispatched 16, 47 and 51 of the 57 expected requests. The counts measure how often each model delegated. The study assessed the quality of spoken results separately.
- [Haru-4B](https://blog.higurashi.ai/melte/haru4b/) builds on Qwen3.5-4B. Its authors report over 40 million hours of multilingual speech. Their training scale gives little guidance on the minimum needed for a focused English task.

A pretrained 4B language model could serve as a comparison for broader delegation. At four bytes each for weights, gradients and two Adam moments, training all four billion parameters would take about 59.6 GiB before activations. Training only small adapters needs its own memory test.

## Repeat the capacity test

[Install the app environment](README.md#install-the-app), close Talkatoo and run this from the repository root in PowerShell. The test uses the bundled Caramel source and needs no model download.

```powershell
.\.venv\Scripts\python.exe .\probe_duplex.py
```
