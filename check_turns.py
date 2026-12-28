"""Regression checks for unsolicited speech. No physical audio devices."""

import argparse

import numpy as np
import soundfile as sf
import soxr

from local_model import BASE, LocalModel, MODELS


def check(model):
    n = model.frame_samples
    fps = 24000 / n
    clip, sr = sf.read(BASE / "scratch/test-input.wav", dtype="float32")
    # Use just the first question before the long pause in test-voice.ps1.
    speech = soxr.resample(clip, sr, 24000)[:round(1.76 * fps) * n].reshape(-1, n)
    zero = np.zeros(n, np.float32)
    rng = np.random.default_rng(123)
    for seed in (123, 21, 1):
        model.reset(seed=seed)
        for _ in range(round(12 * fps)):
            assert not model.process(zero).any(), "Unprompted output"
        for _ in range(round(2 * fps)):
            noise = rng.standard_normal(n, dtype=np.float32) * .002
            assert not model.process(noise).any(), "Noise triggered output"
        assert not model.turns.permit
        print(f"Seed {seed} passed 12 s of silence and 2 s of background noise")

    model.reset()
    for f in speech:
        assert not model.process(f, muted=True).any()
    assert not model.turns.permit and not model.turns.talking
    print("Muted speech ignored")

    model.reset(seed=123)
    opens = 0
    playback = []
    user_heard = False
    delay = round(.24 * fps)
    for i in range(round(20.8 * fps)):
        mic = speech[i] if i < len(speech) else zero
        # A fraction of the generated sound arrives at the mic about 250 ms later.
        if i >= delay:
            mic = mic + .2 * playback[-delay]
        before = model.turns.permit
        reply = model.process(mic)
        playback.append(reply)
        user_heard |= model.turns.talking
        opens += int(model.turns.permit and not before)
        if i < len(speech):
            assert not reply.any(), "Spoke before the test utterance ended"
    assert user_heard and opens == 1, f"Unexpected number of response windows: {opens}"
    assert not np.any(playback[-round(4.8 * fps):]) and not model.turns.permit
    assert np.max(np.abs(playback)) > .001, "Echo test needs an audible reply"
    print("One response window, then silence despite delayed speaker feedback")

    model.reset()
    for frame in speech:
        model.process(frame)
    for _ in range(round(.8 * fps)):
        model.process(zero)
    assert model.turns.permit
    for f in speech[:round(.48 * fps)]:
        reply = model.process(f)
    assert model.turns.talking and not reply.any(), "Did not yield on new input"
    model.process(zero, muted=True)
    assert not model.turns.talking and not model.turns.permit
    print("Interrupt and mute returned control to the user")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(MODELS), default="Caramel-1")
    with LocalModel(parser.parse_args().model, print) as model:
        check(model)
