"""7. haftanın kat dışı tahmin özetinden hata çiftlerini ve veri seti farklarını üretir."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("angry", "happy", "sad", "fear", "disgust", "neutral")


def main():
    source = ROOT / "sonuclar/hafta7/cv_all_hafta7/cv_summary.json"
    data = json.loads(source.read_text())
    out = ROOT / "sonuclar/hafta8"
    out.mkdir(exist_ok=True)
    with (out / "hata_yonleri.csv").open("w", newline="") as pairs, (out / "veri_setleri.csv").open("w", newline="") as datasets:
        errors = csv.writer(pairs)
        scores = csv.writer(datasets)
        errors.writerow(["model", "gercek", "tahmin", "adet", "gercek_sinif_toplami", "yuzde"])
        scores.writerow(["model", "RAVDESS_yuzde", "CREMA-D_yuzde", "fark_yuzde_puan"])
        for model, result in data["models"].items():
            matrix = result["confusion_matrix"]
            assert len(matrix) == len(CLASSES) and all(len(row) == len(CLASSES) for row in matrix)
            assert sum(map(sum, matrix)) == data["n_eval"]
            for i, row in enumerate(matrix):
                assert abs(row[i] / sum(row) - result["per_class_recall"][CLASSES[i]]) < 1e-8
                for j, count in enumerate(row):
                    if i != j:
                        errors.writerow([model, CLASSES[i], CLASSES[j], count, sum(row), round(100 * count / sum(row), 2)])
            by_dataset = result["oof_by_dataset"]
            r, c = (100 * by_dataset[key]["acc"] for key in ("RAVDESS", "CREMA-D"))
            scores.writerow([model, round(r, 2), round(c, 2), round(r - c, 2)])


if __name__ == "__main__":
    main()
