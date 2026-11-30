"""Eğitilmiş Hafta 7 modeliyle aynı kaydı iki ayrı iş parçacığında sınar."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from app import get_w2v_encoder, get_w2v_head, load_audio, predict_w2v, CLASSES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("ses", type=Path)
    args = parser.parse_args()
    for name in ("scaler.joblib", "model_svm.joblib", "w2v_info.json"):
        if not (args.model_dir / name).is_file():
            parser.error(f"Eksik model dosyası: {args.model_dir / name}")
    scaler, svm, layers = get_w2v_head(args.model_dir, args.model_dir / "w2v_info.json")
    if list(layers) != list(range(3, 10)):
        raise ValueError("7. hafta arayüz modelinde 3–9. katmanlar beklenir.")
    fe, encoder = get_w2v_encoder("facebook/wav2vec2-base")
    raw = args.ses.read_bytes()

    def predict():
        windows, _, _ = load_audio(raw, args.ses.suffix)
        if windows is None:
            raise ValueError("Ses kaydında geçerli sinyal yok.")
        probs, _ = predict_w2v(fe, encoder, scaler, svm, layers, windows)
        assert probs.shape == (6,) and np.isfinite(probs).all()
        np.testing.assert_allclose(probs.sum(), 1, atol=1e-5)
        return probs

    results = []
    for run in range(2):
        with ThreadPoolExecutor(max_workers=1) as worker:
            scores = worker.submit(predict).result()
        results.append(scores)
        print(f"Tahmin {run + 1}: {CLASSES[int(scores.argmax())]}")
    np.testing.assert_allclose(*results, atol=1e-5)
    print("Ardışık model tahminleri tutarlı. Tarayıcı ve mikrofon testi ayrıca gerekir.")


if __name__ == "__main__":
    main()
