"""Check the worker protocol without starting a child process."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import local_model


class WorkerTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        interpreter = root / ".venv/Scripts/python.exe"
        interpreter.parent.mkdir(parents=True)
        interpreter.touch()
        self.enterContext(patch.object(local_model, "BASE", root))
        self.enterContext(patch.object(local_model.subprocess, "CREATE_NO_WINDOW", 0, create=True))
        popen = self.enterContext(patch.object(local_model.subprocess, "Popen"))
        self.proc = popen.return_value
        self.proc.stdin = BytesIO()

    def test_startup_failure_closes_the_pipes(self):
        for response, message in [(b'{"error":"Missing weights"}\n', "Missing weights"),
                                  (b"", "Caramel-1 stopped")]:
            with self.subTest(response=response):
                self.proc.stdin = BytesIO()
                self.proc.stdout = BytesIO(response)
                with self.assertRaisesRegex(RuntimeError, message):
                    local_model.LocalModel("Caramel-1")
                self.assertTrue(self.proc.stdout.closed)
                self.assertTrue(self.proc.stdin.closed)

    def test_truncated_frame_is_rejected(self):
        self.proc.stdout = BytesIO(b'{"device":"test"}\n{"state":["",false,false]}\n1234')
        with local_model.LocalModel("Caramel-1") as model:
            with self.assertRaisesRegex(RuntimeError, "Incomplete audio frame"):
                model.process(np.zeros(1920, np.float32))
