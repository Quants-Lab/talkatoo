"""Exercise the real UI and WASAPI output clock with a synthetic mic and silent sink."""

import argparse
import sys
import threading
import time
from unittest.mock import patch

import numpy as np
import sounddevice as sd
import soundfile as sf
import soxr
from PySide6.QtCore import Qt, QTimer

from talkatoo import BASE, MODELS, Window, QApplication


class FileMic:
    def __init__(self, callback, channels, samplerate, blocksize, **unused):
        samples, rate = sf.read(BASE / "scratch/test-input.wav", dtype="float32")
        self.signal = soxr.resample(samples, rate, samplerate)
        self.channels = channels
        self.blocksize = blocksize
        self.interval = blocksize / samplerate
        self.callback = callback
        self.active = False

    def __enter__(self):
        self.active = True
        self.thread = threading.Thread(target=self.feed)
        self.thread.start()
        return self

    def feed(self):
        n = self.blocksize
        due = time.monotonic()
        index = 0
        while self.active:
            packet = np.zeros((n, self.channels), np.float32)
            segment = self.signal[index:index+n]
            packet[:len(segment)] = segment[:, None]
            self.callback(packet, n, None, None)
            index += n
            due += self.interval
            time.sleep(max(0, due-time.monotonic()))

    def __exit__(self, *args):
        self.active = False
        self.thread.join()


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(MODELS), default="Caramel-1")
    ap.add_argument("--switch", action="store_true", help="Switch to the other model and repeat.")
    args = ap.parse_args()
    names = [args.model]
    if args.switch:
        names.extend(name for name in MODELS if name != args.model)
    real_output = sd.OutputStream
    sample_peaks = []
    frame_times = []
    passed = []
    captions = []

    def silent_stream(callback, **kwargs):
        def silence(out, *args):
            try:
                callback(out, *args)
                sample_peaks.append(abs(out).max())
            finally:
                out.fill(0)
        return real_output(callback=silence, **kwargs)

    app = QApplication([])
    with patch.object(sd, "InputStream", FileMic), patch.object(sd, "OutputStream", silent_stream):
        win = Window(initial_model=names[0])
        win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        win.show()

        def loaded(*args):
            print("Ready", win.scope.model, win.source.currentText(), win.sink.currentText())
            def start():
                win.grab().save(str(BASE / f"scratch/ready-{win.scope.model}.png"))
                win.main.click()
            QTimer.singleShot(100, start)

        def frame(mic, reply, ms, drops):
            frame_times.append((mic, reply, ms, drops))
            n = len(frame_times)
            fps = 24000 / MODELS[win.scope.model][1]
            if win.scope.model == "Haru-4B" and win.hint.text().startswith("Haru   /"):
                captions.append(win.hint.text())
                if len(captions) == 12:
                    win.grab().save(str(BASE / "scratch/captions-Haru-4B.png"))
            if n == round(4 * fps):
                win.grab().save(str(BASE / f"scratch/live-{win.scope.model}.png"))
            if n == round(14*fps):
                win.main.click()
            if n == round(15*fps):
                win.mute.click()
            if n == round(16*fps):
                win.mute.click()
            if n == round(17*fps):
                win.main.click()

        def done(error):
            print("End call", len(frame_times), "error", repr(error))
            fps = 24000 / MODELS[win.scope.model][1]
            if error:
                win.close()
            elif len(frame_times) < round(17*fps):
                win.main.click()
            else:
                inp, out, times, gaps = np.array(frame_times).T
                print("ms median, p95, worst", np.percentile(times, [50, 95, 100]))
                print("reported gaps", gaps.max(), "output peak before silencing", max(sample_peaks))
                if win.scope.model == "Haru-4B":
                    print("Haru text visible on", len(captions), "updates")
                passed.append(bool(inp.max() > .001 and inp[round(15*fps)+2:round(16*fps)-1].max() == 0 and
                                   out.max() > .001 and max(sample_peaks) > .001 and
                                   win.call is None and win.main.isEnabled() and
                                   not win.hint.text().startswith("Haru   /") and
                                   (win.scope.model != "Haru-4B" or captions) and
                                   np.percentile(times,95) < 1000 / fps))
                if len(passed) < len(names):
                    frame_times.clear()
                    sample_peaks.clear()
                    win.models[names[len(passed)]].click()
                else:
                    win.close()

        win.worker.loaded.connect(loaded)
        win.worker.live.connect(lambda: print("Audio stream open"))
        win.worker.levels.connect(frame)
        win.worker.finished_call.connect(done)
        win.worker.failed.connect(lambda msg: (print(msg), win.close()))
        QTimer.singleShot(150000, win.close)
        app.exec()
    return 0 if passed == [True] * len(names) else 1


if __name__ == "__main__":
    sys.exit(run())
