import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from demo_input import read_input


class InputSwitchTest(unittest.TestCase):
    def test_file_microphone_then_file(self):
        ui = Mock()
        ui.radio.side_effect = ["Dosya yükle", "Mikrofon", "Dosya yükle"]
        upload = ui.file_uploader.return_value
        upload.name = "kayit.FLAC"
        upload.getvalue.return_value = b"dosya"
        ui.audio_input.return_value.getvalue.return_value = b"mikrofon"
        self.assertEqual(read_input(ui), (b"dosya", ".flac"))
        self.assertEqual(read_input(ui), (b"mikrofon", ".wav"))
        self.assertEqual(read_input(ui), (b"dosya", ".flac"))
        self.assertEqual(ui.audio_input.call_count, 1)

    def test_empty_active_input(self):
        ui = Mock()
        for source in ("Dosya yükle", "Mikrofon"):
            ui.radio.return_value = source
            ui.file_uploader.return_value = ui.audio_input.return_value = None
            self.assertEqual(read_input(ui), (None, ".wav"))
