import io
import sys
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from app import load_audio


class AudioTest(unittest.TestCase):
    def test_digital_silence(self):
        stream = io.BytesIO()
        with wave.open(stream, "wb") as f:
            f.setparams((1, 2, 16000, 16000, "NONE", "not compressed"))
            f.writeframes(bytes(32000))
        self.assertEqual(load_audio(stream.getvalue()), (None, None, None))
