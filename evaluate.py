"""Evaluate a Dev prediction file without loading the encoder."""
import argparse
import json
from pathlib import Path
import numpy as np

ASPECTS = ["BATTERY", "CAMERA", "DESIGN", "FEATURES", "GENERAL", "PERFORMANCE",
           "PRICE", "SCREEN", "SER&ACC", "STORAGE"]
LABELS = ["NONE", "Negative", "Neutral", "Positive"]


def summarize(gold, pred):
    if gold.shape != pred.shape or gold.ndim != 2 or gold.shape[1] != len(ASPECTS) or not len(gold):
        raise ValueError("Expected matching, non-empty review-by-aspect matrices")
    if not all(np.isin(values, range(4)).all() for values in (gold, pred)):
        raise ValueError("Unknown label index")
    scores = []
    slices = {}
    for j, aspect in enumerate(ASPECTS):
        true, guess = gold[:, j], pred[:, j]
        for label in range(1, 4):
            support = (true == label).sum() + (guess == label).sum()
            hits = ((true == label) & (guess == label)).sum()
            scores.append(float(2 * hits / support) if support else 0.0)
        slices[aspect] = {
            "spurious": int(((true == 0) & (guess != 0)).sum()),
            "missed": int(((true != 0) & (guess == 0)).sum()),
            "sentiment": int(((true != 0) & (guess != 0) & (true != guess)).sum()),
        }
    return {"reviews": len(gold), "pairs": gold.size, "errors": int((gold != pred).sum()),
            "joint_macro_f1_30": float(np.mean(scores)), "aspect_errors": slices}


def evaluate(path):
    if path.suffix.lower() == ".xlsx":
        import pandas as pd
        df = pd.read_excel(path, sheet_name="Dự đoán chi tiết")
        matrices = []
        for column in ("Nhãn đúng", "BamiBERT dự đoán"):
            table = df.pivot(index="Mã mẫu", columns="Khía cạnh", values=column)
            if set(table.columns) != set(ASPECTS):
                raise ValueError("Unexpected aspect schema")
            matrices.append(table[ASPECTS].apply(lambda s: s.map(LABELS.index)).to_numpy())
        return summarize(*matrices)
    with np.load(path, allow_pickle=False) as data:
        gold, logits = data["y"], data["logits"]
        if logits.shape != (*gold.shape, 4) or not np.isfinite(logits).all():
            raise ValueError("Invalid logits")
        result = summarize(gold, logits.argmax(axis=-1))
        if "model_sha" in data:
            result["model_sha256"] = str(data["model_sha"].item())
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.file), ensure_ascii=False, indent=2))
