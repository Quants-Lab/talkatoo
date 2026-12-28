"""Local Windows voice interface for Haru-4B and Caramel-1."""

from collections import deque
import ctypes
import logging
import math
from pathlib import Path
import queue
import statistics
import sys
import time

from PySide6.QtCore import Qt, QThread, Signal, QRectF, QPointF, QSize
from PySide6.QtGui import (QColor, QFont, QIcon, QPainter, QPen, QPixmap,
                           QLinearGradient, QPainterPath)
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QComboBox, QHBoxLayout, QLabel,
    QPushButton, QSlider, QStyledItemDelegate, QVBoxLayout, QWidget)

from local_model import LocalModel, MODELS

BASE = Path(__file__).resolve().parent
TITLE = "Talkatoo  ·  Local voice"


def font(size, weight=QFont.Weight.Normal, family="Segoe UI"):
    result = QFont(family)
    result.setPixelSize(size)
    result.setWeight(weight)
    return result


def symbol(kind, ink="#292721"):
    image = QPixmap(72, 72)
    image.fill(Qt.GlobalColor.transparent)
    p = QPainter(image)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(3, 3)
    pen = QPen(QColor(ink), 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
               Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    if kind == "logo":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#e9763f"))
        p.drawRoundedRect(QRectF(0, 0, 24, 24), 7, 7)
        p.setPen(QPen(QColor("#fff8ef"), 1.9, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for x, height in zip((5, 8.5, 12, 15.5, 19), (3, 8, 14, 8, 3)):
            p.drawLine(QPointF(x, 12-height/2), QPointF(x, 12+height/2))
    elif kind in ("mic", "mute"):
        p.drawRoundedRect(QRectF(9, 2, 6, 13), 3, 3)
        p.drawArc(QRectF(5, 5, 14, 14), 180*16, 180*16)
        p.drawLine(12, 19, 12, 22)
        if kind == "mute":
            p.drawLine(2, 2, 22, 22)
    elif kind == "stop":
        p.setBrush(QColor(ink))
        p.drawRoundedRect(QRectF(6, 6, 12, 12), 2, 2)
    elif kind == "speaker":
        path = QPainterPath(QPointF(3, 9))
        for x, y in [(7, 9), (12, 5), (12, 19), (7, 15), (3, 15)]:
            path.lineTo(x, y)
        path.closeSubpath()
        p.drawPath(path)
        for r in (5, 9):
            p.drawArc(QRectF(12-r, 12-r, r*2, r*2), -44*16, 88*16)
    elif kind == "arrow":
        p.drawLine(7, 10, 12, 15)
        p.drawLine(12, 15, 17, 10)
    p.end()
    return QIcon(image)


class DeviceBox(QComboBox):
    def __init__(self):
        super().__init__()
        self.setItemDelegate(QStyledItemDelegate(self))
        self.setMinimumHeight(43)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        symbol("arrow", "#726d64").paint(painter, self.width()-35, (self.height()-18)//2, 18, 18)
        painter.end()


class Scope(QWidget):
    """Separate rolling level displays for the person and the model."""
    def __init__(self):
        super().__init__()
        self.setFixedHeight(195)
        self.status = "Starting up"
        self.model = "Haru-4B"
        self.live = False
        self.timing = ""
        self.history = [deque([0.0]*48, maxlen=48) for _ in range(2)]
        self.muted = False
        self.started_at = None

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        gradient = QLinearGradient(0, 0, w, self.height())
        gradient.setColorAt(0, QColor("#242723"))
        gradient.setColorAt(1, QColor("#363029"))
        p.setBrush(gradient)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(self.rect()), 19, 19)
        p.setPen(QColor("#fffbf6"))
        p.setFont(font(27, QFont.Weight.DemiBold))
        p.drawText(22, 40, self.model)
        p.setFont(font(14))
        p.setPen(QColor("#dedbd3"))
        p.drawText(23, 65, self.status)
        if self.started_at is not None:
            elapsed = int(time.monotonic()-self.started_at)
            info = f"{elapsed//60:02}:{elapsed%60:02}"
        else:
            info = "133 ms frames" if self.model == "Haru-4B" else "80 ms frames"
        p.setFont(font(15, QFont.Weight.Normal, "Consolas"))
        p.setPen(QColor("#efdfca"))
        p.drawText(QRectF(w-144, 20, 120, 25), Qt.AlignmentFlag.AlignRight, info)
        p.setFont(font(12))
        p.drawText(QRectF(w-194, 50, 170, 21), Qt.AlignmentFlag.AlignRight, self.timing)
        p.setPen(QColor("#4f4e46"))
        p.drawLine(22, 84, w-22, 84)
        p.drawLine(w//2, 104, w//2, 174)
        for lane, label in enumerate(("Mic muted" if self.muted else "You", self.model.split("-")[0])):
            x0 = 24 + (w/2 - 1) * lane
            color = QColor("#b1ddcb" if not lane else "#ffac72")
            p.setPen(color)
            p.setFont(font(13, QFont.Weight.DemiBold))
            p.drawText(QPointF(x0, 116), label)
            for i, level in enumerate(self.history[lane]):
                x = x0 + (w/2 - 50) * i / 47
                h = min(22, 0.65 + 62 * math.sqrt(level))
                if not self.live:
                    # Static placeholder, distinct from an active level meter.
                    h = 1 + (10 + 6*math.sin(i*.47+lane))*math.sin(i*.15+lane)**2
                color.setAlpha(245 if self.live else 110)
                p.setPen(QPen(color, 2.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
                p.drawLine(QPointF(x, 150-h), QPointF(x, 150+h))
        p.end()


class Worker(QThread):
    status = Signal(str)
    loaded = Signal(object, object, str)
    live = Signal()
    levels = Signal(float, float, float, int)
    finished_call = Signal(str)
    failed = Signal(str)

    def __init__(self):
        super().__init__()
        self.jobs = queue.Queue()

    def run(self):
        from audio_io import devices
        model = None
        try:
            while True:
                job = self.jobs.get()
                if job is None:
                    return
                if isinstance(job, str):
                    if model is not None:
                        self.status.emit(f"Releasing {model.name}")
                        model.close()
                        model = None
                    try:
                        inputs, outputs = devices()
                        model = LocalModel(job, self.status.emit)
                        self.loaded.emit(inputs, outputs, model.gpu)
                    except Exception as exc:
                        logging.exception("Model load failed")
                        self.failed.emit(str(exc))
                    continue
                error = ""
                try:
                    if not job.stop.is_set():
                        job.run(model, self.live.emit, self.levels.emit)
                except Exception as exc:
                    logging.exception("Audio failed")
                    error = str(exc)
                finally:
                    job.stop.set()
                    del job
                try:
                    model.clear()
                except Exception as exc:
                    logging.exception("Model reset failed")
                    self.failed.emit(error or str(exc))
                    continue
                self.finished_call.emit(error)
        finally:
            if model is not None:
                model.close()


STYLE = """
QWidget { background: #f7f5f0; color: #2d2b26; font-family: 'Segoe UI'; font-size: 14px; }
QLabel#brand { font-size: 21px; font-weight: 650; }
QLabel#device { color: #65635d; font-size: 12px; }
QLabel#hint { color: #6a665e; font-size: 13px; }
QLabel#problem { color: #a03421; font-size: 13px; }
QLabel#label { color: #4f4c46; font-size: 13px; font-weight: 600; }
QCheckBox { spacing: 8px; font-size: 14px; color: #3d3b36; }
QCheckBox:disabled { color: #65635d; }
QComboBox { background: #fffefa; border: 1px solid #d8d4ca; border-radius: 9px; padding: 4px 35px 4px 12px; }
QComboBox::drop-down { width: 0px; border: none; }
QComboBox::down-arrow { image: none; }
QComboBox:focus, QComboBox:hover { border-color: #b76940; }
QComboBox:disabled { color: #77756b; background: #f1efe8; }
QComboBox QAbstractItemView { background: #fffefa; border: 1px solid #d8d4ca; selection-background-color: #f9dec8; selection-color: #2d2b26; outline: 0; }
QComboBox QAbstractItemView::item { min-height: 34px; padding: 2px 10px; }
QPushButton { border: 1px solid #d6d1c6; background: #fffefa; border-radius: 11px; color: #292721; padding: 0 16px; font-weight: 600; font-size: 15px; }
QPushButton:hover { background: #efede5; }
QPushButton#model { font-size: 14px; border-radius: 9px; }
QPushButton#model:checked { background: #353931; color: #fffaf4; border: 1px solid #353931; }
QPushButton#model:disabled:!checked { color: #8a857c; background: #f1efe8; }
QPushButton#start { background: #ff9d60; border: none; color: #2b201a; }
QPushButton#start:hover { background: #ffae79; }
QPushButton#end { background: #3b322e; border: none; color: #fffaf4; }
QPushButton#end:hover { background: #584039; }
QPushButton:focus { border: 2px solid #a16443; }
QPushButton#start:disabled, QPushButton#end:disabled { background: #e7e2da; color: #756f67; }
QSlider::groove:horizontal { background: #dfdcd2; height: 5px; border-radius: 2px; }
QSlider::sub-page:horizontal { background: #474a42; border-radius: 2px; }
QSlider::handle:horizontal { background: #353931; width: 15px; margin: -5px 0; border-radius: 7px; }
"""


def label(s, name="label"):
    item = QLabel(s)
    item.setTextFormat(Qt.TextFormat.PlainText)
    item.setObjectName(name)
    return item


class Window(QWidget):
    def __init__(self, initial_model="Haru-4B"):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.setWindowIcon(symbol("logo"))
        self.setMinimumWidth(475)
        self.resize(536, 693)
        self.setStyleSheet(STYLE)
        self.call = None
        self.closing = False
        self.times = deque(maxlen=40)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 19)
        outer.setSpacing(0)
        header = QHBoxLayout()
        mark = QLabel()
        mark.setPixmap(symbol("logo").pixmap(30, 30))
        header.addWidget(mark)
        header.addSpacing(9)
        header.addWidget(label("Talkatoo", "brand"))
        header.addStretch()
        self.device = label("On device", "device")
        header.addWidget(self.device)
        outer.addLayout(header)
        outer.addSpacing(17)
        choices = QHBoxLayout()
        choices.setSpacing(8)
        self.selector = QButtonGroup(self)
        self.models = {}
        for name in MODELS:
            button = QPushButton(name)
            button.setObjectName("model")
            button.setCheckable(True)
            button.setMinimumHeight(37)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            self.selector.addButton(button)
            self.models[name] = button
            choices.addWidget(button)
        self.selector.buttonClicked.connect(lambda button: self.select_model(button.text()))
        outer.addLayout(choices)
        outer.addSpacing(13)
        self.scope = Scope()
        outer.addWidget(self.scope)
        outer.addSpacing(17)
        self.listen_first = QCheckBox("Wait for my voice and give one reply at a time")
        self.listen_first.setChecked(True)
        self.listen_first.setToolTip("Turn this off to allow the model to start talking on its own.")
        self.listen_first.toggled.connect(self.mode_hint)
        outer.addWidget(self.listen_first)
        self.source, self.sink = DeviceBox(), DeviceBox()
        for title, combo in [("Microphone", self.source), ("Output device", self.sink)]:
            outer.addSpacing(15)
            outer.addWidget(label(title))
            outer.addSpacing(6)
            combo.setAccessibleName(title)
            outer.addWidget(combo)
        outer.addSpacing(16)
        row = QHBoxLayout()
        row.setSpacing(11)
        speaker = QLabel()
        speaker.setPixmap(symbol("speaker", "#4f4c46").pixmap(18, 18))
        row.addWidget(speaker)
        row.addWidget(label("Voice volume"))
        self.volume = QSlider(Qt.Orientation.Horizontal)
        self.volume.setRange(0, 100)
        self.volume.setValue(70)
        self.volume.setAccessibleName("Voice volume")
        self.volume.valueChanged.connect(self.adjust)
        row.addWidget(self.volume, 1)
        self.percent = label("70%")
        self.percent.setFixedWidth(38)
        self.percent.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.percent)
        outer.addLayout(row)
        outer.addSpacing(19)
        controls = QHBoxLayout()
        controls.setSpacing(10)
        self.main = QPushButton("Getting ready…")
        self.mute = QPushButton("Mute")
        for button in (self.mute, self.main):
            button.setMinimumHeight(50)
            button.setIconSize(QSize(21, 21))
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            controls.addWidget(button, int(button == self.main))
        self.main.setObjectName("start")
        self.main.setEnabled(False)
        self.main.clicked.connect(self.toggle)
        self.mute.hide()
        self.mute.clicked.connect(self.toggle_mute)
        outer.addLayout(controls)
        outer.addSpacing(10)
        self.hint = label("Use headphones to prevent echo. Audio stays on this device.", "hint")
        self.hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.hint.setWordWrap(True)
        outer.addWidget(self.hint)
        outer.addStretch()
        self.worker = Worker()
        self.worker.status.connect(self.status)
        self.worker.loaded.connect(self.loaded)
        self.worker.live.connect(self.live)
        self.worker.levels.connect(self.levels)
        self.worker.finished_call.connect(self.ready)
        self.worker.failed.connect(self.failed)
        self.worker.finished.connect(self.on_exit)
        self.worker.start()
        self.select_model(initial_model)

    def enable_choices(self, enabled):
        for button in self.models.values():
            button.setEnabled(enabled)

    def select_model(self, name):
        if self.call or (self.scope.model == name and self.main.isEnabled()):
            return
        self.models[name].setChecked(True)
        self.enable_choices(False)
        self.scope.model = name
        self.scope.timing = ""
        self.main.setEnabled(False)
        self.main.setText("Loading model…")
        self.main.setIcon(QIcon())
        self.listen_first.setEnabled(False)
        self.message("One model runs at a time. The microphone is off.")
        self.status(f"Starting {name}")
        self.worker.jobs.put(name)

    def status(self, message):
        self.scope.status = message
        self.scope.update()

    def loaded(self, inputs, outputs, gpu):
        self.device.setText("Local   /   " + gpu.replace("NVIDIA GeForce ", ""))
        for devices, combo in [(inputs, self.source), (outputs, self.sink)]:
            old = combo.currentText()
            combo.clear()
            for device in devices:
                combo.addItem(device["name"], device)
            if old:
                combo.setCurrentText(old)
        if not inputs or not outputs:
            self.failed("Connect a microphone and output device, then reopen Talkatoo.")
        else:
            logging.info("Ready on %s. %s loaded.", gpu, self.scope.model)
            self.ready("")

    def message(self, text, error=False):
        self.hint.setObjectName("problem" if error else "hint")
        self.hint.style().polish(self.hint)
        self.hint.setText(text)

    def mode_hint(self):
        if self.listen_first.isChecked():
            self.message("Use headphones to prevent echo. Audio stays on this device.")
        else:
            self.message("Free conversation lets the model speak even when you’re silent.")

    def ready(self, error):
        self.call = None
        self.enable_choices(True)
        self.source.setEnabled(True)
        self.sink.setEnabled(True)
        self.listen_first.setEnabled(True)
        self.mute.hide()
        self.main.setObjectName("start")
        self.main.setIcon(symbol("mic"))
        self.main.setText("Start conversation")
        self.main.setEnabled(True)
        self.main.style().polish(self.main)
        self.scope.live = self.scope.muted = False
        self.scope.started_at = None
        self.scope.timing = ""
        for history in self.scope.history:
            history.clear()
            history.extend([0.0]*48)
        self.status("Ready   ·   Microphone off" if not error else "Audio stopped")
        if error:
            self.message(error, True)
        else:
            self.mode_hint()

    def failed(self, error):
        self.call = None
        self.enable_choices(True)
        self.source.setEnabled(True)
        self.sink.setEnabled(True)
        self.scope.live = False
        self.scope.started_at = None
        self.scope.timing = ""
        self.mute.hide()
        self.main.setEnabled(False)
        self.main.setText("Unavailable")
        self.status("Couldn’t start")
        self.message(error, True)

    def adjust(self, value):
        self.percent.setText(f"{value}%")
        if self.call:
            self.call.volume = value / 100

    def toggle(self):
        if self.call:
            self.main.setEnabled(False)
            self.call.stop.set()
            self.mute.hide()
            self.status("Ending conversation")
            return
        from audio_io import Call
        self.times.clear()
        self.call = Call(self.source.currentData(), self.sink.currentData(),
                         self.volume.value()/100, self.listen_first.isChecked())
        self.enable_choices(False)
        self.source.setEnabled(False)
        self.sink.setEnabled(False)
        self.listen_first.setEnabled(False)
        self.main.setObjectName("end")
        self.main.setIcon(symbol("stop", "#fffbf6"))
        self.main.setText("End conversation")
        self.main.style().polish(self.main)
        self.status("Opening audio devices")
        if self.call.listen_first:
            self.message("Say a sentence, then pause. Speak again to interrupt.")
        else:
            self.mode_hint()
        self.worker.jobs.put(self.call)

    def live(self):
        if not self.call or self.call.stop.is_set():
            return
        self.mute.setText("Mute")
        self.mute.setIcon(symbol("mute"))
        self.mute.show()
        self.scope.live = True
        self.scope.started_at = time.monotonic()
        self.status("Live   ·   " + self.call.activity)

    def toggle_mute(self):
        if not self.call:
            return
        muted = self.scope.muted = self.call.muted = not self.call.muted
        self.mute.setText("Unmute" if muted else "Mute")
        self.mute.setIcon(symbol("mic" if muted else "mute"))
        self.status("Live   ·   Microphone muted" if muted else "Live   ·   " + self.call.activity)

    def levels(self, mic, reply, ms, drops):
        if self.call and not self.call.muted and not self.call.stop.is_set():
            self.status("Live   ·   " + self.call.activity)
            if self.scope.model == "Haru-4B":
                words = " ".join(self.call.caption.split())
                if words:
                    latest = self.hint.fontMetrics().elidedText(
                        words, Qt.TextElideMode.ElideLeft, self.hint.width() - 60)
                    self.hint.setText("Haru   /   " + latest)
                elif self.call.listen_first:
                    self.hint.setText("Say a sentence, then pause. Speak again to interrupt.")
        self.times.append(ms)
        self.scope.timing = f"{statistics.median(self.times):.0f} ms / frame"
        if drops:
            self.scope.timing += f"   ·   {drops} gaps"
        self.scope.history[0].append(mic)
        self.scope.history[1].append(reply)
        self.scope.update()

    def closeEvent(self, event):
        if self.worker.isRunning():
            event.ignore()
            if not self.closing:
                self.closing = True
                self.hide()
                if self.call:
                    self.call.stop.set()
                self.worker.jobs.put(None)
        else:
            event.accept()

    def on_exit(self):
        if self.closing:
            self.worker.wait()
            QApplication.quit()


def launch():
    logging.basicConfig(filename=BASE / "talkatoo.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    if sys.platform == "win32":
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Talkatoo.LocalVoice")
        user = ctypes.windll.user32
        user.FindWindowW.restype = ctypes.c_void_p
        other = user.FindWindowW(None, TITLE)
        if other:
            hwnd = ctypes.c_void_p(other)
            if user.IsIconic(hwnd):
                user.ShowWindow(hwnd, 9)
            user.SetForegroundWindow(hwnd)
            return
    app = QApplication(sys.argv)
    haru_ready = ((BASE / "models/haru-4b/model.safetensors").exists()
                  and (BASE / ".haru-env/Scripts/python.exe").exists())
    window = Window("Haru-4B" if haru_ready else "Caramel-1")
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    launch()
