"""Test turn timing for both models with deterministic speech scores."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import soxr  # Load the native extension before patching sys.modules.

# These tests exercise the state machine independently of the trained detector.
torch = SimpleNamespace(no_grad=lambda: lambda fn: fn)
vad = SimpleNamespace(load_silero_vad=None)
with patch.dict(sys.modules, torch=torch, silero_vad=vad):
    import turns


class TurnTests(unittest.TestCase):
    def setUp(self):
        detector = self.enterContext(patch.object(turns, "Speech"))
        detector.return_value.score.return_value = .95
        self.n = 1920
        self.speech = np.full(self.n, .1, np.float32)
        self.quiet = np.zeros_like(self.speech)

    def test_silence_and_one_spurious_hit_cannot_start_a_reply(self):
        control = turns.Turns(self.n)
        control.listen(self.speech)
        for _ in range(20):
            self.assertFalse(control.listen(self.quiet))
            self.assertFalse(control.output(self.speech).any())

    def test_confirmed_speech_then_pause_permits_only_one_reply(self):
        for n, pause, tail in [(1920, 6, 9), (3200, 4, 5)]:
            with self.subTest(samples=n):
                control = turns.Turns(n)
                speech = np.full(n, .1, np.float32)
                quiet = np.zeros_like(speech)
                for _ in range(2):
                    self.assertFalse(control.listen(speech))
                self.assertTrue(control.talking)
                for _ in range(pause - 1):
                    self.assertFalse(control.listen(quiet))
                self.assertTrue(control.listen(quiet))
                np.testing.assert_array_equal(control.output(speech), speech)
                for _ in range(tail):
                    control.output(quiet)
                self.assertFalse(control.permit)
                self.assertFalse(control.output(speech).any())

    def test_echo_is_ignored_but_a_new_speaker_can_interrupt(self):
        control = turns.Turns(self.n)
        control.listen(self.speech)
        control.listen(self.speech)
        for _ in range(6):
            control.listen(self.quiet)
        reply = np.random.default_rng(1).standard_normal(self.n, dtype=np.float32)
        control.output(reply)
        for _ in range(2):
            self.assertTrue(control.listen(.2 * reply))
        control.listen(self.speech)
        self.assertFalse(control.listen(self.speech))
        self.assertTrue(control.talking)
        self.assertFalse(control.output(reply).any())
