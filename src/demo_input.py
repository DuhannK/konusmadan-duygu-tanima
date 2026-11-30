"""Streamlit arayüzü için ses kaynağı seçimi."""
from pathlib import Path


def read_input(ui):
    source = ui.radio("Ses kaynağı", ["Dosya yükle", "Mikrofon"], horizontal=True)
    if source == "Mikrofon":
        recording = ui.audio_input("Kaydetmek için tıklayın, 2–5 sn konuşun")
        return (recording.getvalue(), ".wav") if recording is not None else (None, ".wav")

    upload = ui.file_uploader("Ses dosyası (wav, mp3, ogg, flac, m4a)",
                              type=["wav", "mp3", "ogg", "flac", "m4a"])
    if upload is None:
        return None, ".wav"
    return upload.getvalue(), Path(upload.name).suffix.lower() or ".wav"
