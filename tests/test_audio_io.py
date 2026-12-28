"""Exercise the live callbacks with arrays instead of physical devices."""

import sys
import unittest
from unittest.mock import patch

import numpy as np
import soxr  # Load the native extension before patching sys.modules.

with patch.dict(sys.modules, {"sounddevice": object()}):
    from audio_io import Call, Converter


class ConversionTests(unittest.TestCase):
    def test_odd_callback_sizes_preserve_filter_history_and_phase(self):
        signal = np.random.default_rng(0).standard_normal(4800, dtype=np.float32)
        for src, dst in [(48000, 24000), (24000, 48000), (24000, 24000)]:
            with self.subTest(src=src, dst=dst):
                convert = Converter(src, dst)
                chunks = np.split(signal, [1, 62, 963, 2001])
                stream = np.concatenate([convert(chunk) for chunk in chunks])
                self.assertEqual(stream.size, signal.size * dst // src)
                self.assertEqual(stream.dtype, np.float32)
                np.testing.assert_allclose(stream, Converter(src, dst)(signal), atol=1e-6)

    def test_downsampling_removes_frequencies_above_nyquist(self):
        time = np.arange(4800) / 48000
        for frequency, amplitude in [(1000, 1), (18000, 0)]:
            with self.subTest(frequency=frequency):
                tone = np.sin(2 * np.pi * frequency * time).astype(np.float32)
                out = Converter(48000, 24000)(tone)
                self.assertAlmostEqual(float(np.abs(out[64:]).max()), amplitude, delta=.01)


class CallTests(unittest.TestCase):
    def setUp(self):
        device = {"default_samplerate": 24000}
        self.call = Call(device, device, volume=1)
        self.stereo = np.full((240, 2), [.25, .75], dtype=np.float32)

    def test_mute_replaces_capture_with_silence_without_losing_frames(self):
        for muted, expected in [(False, .5), (True, 0), (False, .5)]:
            self.call.muted = muted
            self.call.capture(self.stereo, 240, None, False)
            captured = self.call.mic_queue.get_nowait()
            self.assertEqual(captured.shape, (240,))
            np.testing.assert_array_equal(captured, expected)

    def test_guided_mute_discards_the_current_and_queued_reply(self):
        self.call.started = True
        self.call.current = np.ones(120, np.float32)
        self.call.playback.append(np.ones(240, np.float32))
        for muted in (True, False):
            self.call.muted = muted
            out = self.stereo.copy()
            self.call.render(out, 240, None, False)
            self.assertFalse(out.any())
        self.assertFalse(self.call.started)
        self.assertEqual(self.call.drops, 0)
