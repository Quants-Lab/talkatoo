"""Generate Talkatoo's optional Haru voice reference from silence."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).resolve().parent / "assets/haru-voice.wav")
    dest = parser.parse_args().output
    if dest.exists():
        parser.error(f"{dest} already exists. Choose another --output path.")

    import numpy as np
    import soundfile as sf
    from haru_engine import load_haru
    from haru import DuplexConfig, DuplexSession
    from haru.prompt import card_templates, render_card

    card = render_card({
        "name": "Haru", "gender": "female",
        "persona": "Haru is a friendly woman who speaks clear, natural English. "
                   "She is curious, helpful, and a good listener.",
        "situation": "Haru opens the call by introducing herself to a new friend "
                     "in English and telling them a little about herself.",
    }, card_templates()["templates"]["en"])
    session = DuplexSession(load_haru(), system_prompt=card,
                            config=DuplexConfig(speak_first=True, seed=21))
    silence = np.zeros(3200, np.float32)
    frames = [session.start().audio]
    frames.extend(session.step(silence).audio for _ in range(85))
    signal = np.concatenate(frames)
    if (signal.shape != (86 * 3200,) or not np.isfinite(signal).all()
            or np.max(np.abs(signal)) < .001):
        raise RuntimeError("Haru produced an invalid or silent reference.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        sf.write(stream, signal, 24000, format="WAV", subtype="PCM_16")
    print(f"Wrote {dest}")


if __name__ == "__main__":
    main()
