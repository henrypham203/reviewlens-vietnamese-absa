"""
Fixed 30-Pair Evaluator for Vietnamese Smartphone ABSA (UIT-ViSFD).
Evaluates any model predictions (PhoBERT, BamiBERT, ViSoBERT, SVM) across all
30 {Aspect#Sentiment} pairs (10 aspects x 3 sentiments: Positive, Negative, Neutral).

Supports two input schemas automatically:
1. Wide review-level schema (e.g., results/predictions/phobert_dev.csv):
   - Requires 'gold_label' and 'pred_label' (formatted as '{ASPECT#Sentiment};...')
     OR '<ASPECT>_pred' columns alongside 'gold_label'.
2. Long pair-level schema (group common format in Excel tracker):
   - Columns: 'sample_id', 'review', 'aspect', 'true_label', 'predicted_label', 'model'

Usage:
    python -m src.evaluation.eval_30_pairs \
        --pred_csv results/predictions/phobert_dev.csv \
        --model_name PhoBERT \
        --out_csv results/hung/phobert_dev_30pairs_stats.csv
"""

import argparse
import os
import re
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_fscore_support

ASPECTS = [
    "SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE",
    "STORAGE", "DESIGN", "PRICE", "GENERAL", "SER&ACC"
]
SENTIMENTS = ["Positive", "Negative", "Neutral"]
PAIR_LABELS = [(a, s) for a in ASPECTS for s in SENTIMENTS]


def _parse_braced_pairs(label_str):
    pairs = set()
    if pd.isna(label_str) or not str(label_str).strip():
        return pairs
    for m in re.findall(r"\{(.*?)\}", str(label_str)):
        if "#" in m:
            asp, sent = [x.strip() for x in m.split("#", 1)]
            if asp in ASPECTS and sent in SENTIMENTS:
                pairs.add((asp, sent))
    return pairs


def load_pair_matrices(pred_csv):
    """
    Loads ground-truth and predicted binary matrices of shape (num_reviews, 30).
    """
    df = pd.read_csv(pred_csv)

    # Case 1: Long schema (sample_id, review, aspect, true_label, predicted_label, model)
    if {"sample_id", "aspect", "true_label", "predicted_label"}.issubset(df.columns):
        sample_ids = sorted(df["sample_id"].unique())
        id_to_idx = {sid: idx for idx, sid in enumerate(sample_ids)}
        n = len(sample_ids)
        y_true = np.zeros((n, len(PAIR_LABELS)), dtype=int)
        y_pred = np.zeros((n, len(PAIR_LABELS)), dtype=int)

        for _, row in df.iterrows():
            i = id_to_idx[row["sample_id"]]
            asp = str(row["aspect"]).strip()
            t_lbl = str(row["true_label"]).strip()
            p_lbl = str(row["predicted_label"]).strip()
            if asp in ASPECTS:
                if t_lbl in SENTIMENTS:
                    y_true[i, PAIR_LABELS.index((asp, t_lbl))] = 1
                if p_lbl in SENTIMENTS:
                    y_pred[i, PAIR_LABELS.index((asp, p_lbl))] = 1
        return y_true, y_pred, n

    # Case 2: Wide review-level schema
    if "gold_label" not in df.columns:
        raise ValueError(f"Unsupported CSV schema in {pred_csv}. Columns found: {df.columns.tolist()}")

    n = len(df)
    y_true = np.zeros((n, len(PAIR_LABELS)), dtype=int)
    y_pred = np.zeros((n, len(PAIR_LABELS)), dtype=int)

    has_pred_label_col = "pred_label" in df.columns
    has_per_aspect_cols = all(f"{a}_pred" in df.columns for a in ASPECTS)

    if not has_pred_label_col and not has_per_aspect_cols:
        raise ValueError("Wide CSV must contain either 'pred_label' or '<ASPECT>_pred' columns.")

    for i, row in df.iterrows():
        gold_pairs = _parse_braced_pairs(row["gold_label"])
        for pair in gold_pairs:
            y_true[i, PAIR_LABELS.index(pair)] = 1

        if has_pred_label_col:
            pred_pairs = _parse_braced_pairs(row["pred_label"])
        else:
            pred_pairs = set()
            for asp in ASPECTS:
                val = str(row[f"{asp}_pred"]).strip()
                if val in SENTIMENTS:
                    pred_pairs.add((asp, val))

        for pair in pred_pairs:
            y_pred[i, PAIR_LABELS.index(pair)] = 1

    return y_true, y_pred, n


def evaluate_30_pairs(pred_csv, model_name="Model", out_csv=None):
    y_true, y_pred, num_reviews = load_pair_matrices(pred_csv)

    tp_total = int((y_true & y_pred).sum())
    pred_total = int(y_pred.sum())
    gold_total = int(y_true.sum())

    pair_micro_p = precision_score(y_true, y_pred, average="micro", zero_division=0)
    pair_micro_r = recall_score(y_true, y_pred, average="micro", zero_division=0)
    pair_micro_f1 = f1_score(y_true, y_pred, average="micro", zero_division=0)

    joint_macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    joint_macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    joint_macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Sentiment confusion counts on reviews where the aspect is present in gold
    # (tracks how often a gold Positive/Negative/Neutral aspect is predicted as Pos/Neg/Neu/NONE)
    confusion_counts = {s: {"Positive": 0, "Negative": 0, "Neutral": 0, "Missed_Aspect": 0} for s in SENTIMENTS}
    for i in range(num_reviews):
        for a_idx, asp in enumerate(ASPECTS):
            gold_s = None
            for s_idx, s in enumerate(SENTIMENTS):
                if y_true[i, a_idx * 3 + s_idx] == 1:
                    gold_s = s
                    break
            if gold_s is not None:
                pred_s = "Missed_Aspect"
                for s_idx, s in enumerate(SENTIMENTS):
                    if y_pred[i, a_idx * 3 + s_idx] == 1:
                        pred_s = s
                        break
                confusion_counts[gold_s][pred_s] += 1

    rows = []
    for j, (asp, sent) in enumerate(PAIR_LABELS):
        tp = int(((y_true[:, j] == 1) & (y_pred[:, j] == 1)).sum())
        fp = int(((y_true[:, j] == 0) & (y_pred[:, j] == 1)).sum())
        fn = int(((y_true[:, j] == 1) & (y_pred[:, j] == 0)).sum())
        rows.append({
            "model": model_name,
            "pair": f"{asp}#{sent}",
            "aspect": asp,
            "sentiment": sent,
            "support": int(sup_arr[j]),
            "pred_count": int(y_pred[:, j].sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "total_errors": fp + fn,
            "precision": round(float(p_arr[j]), 4),
            "recall": round(float(r_arr[j]), 4),
            "f1": round(float(f1_arr[j]), 4),
        })

    df_pairs = pd.DataFrame(rows)

    summary = {
        "model": model_name,
        "num_reviews": num_reviews,
        "gold_pairs": gold_total,
        "pred_pairs": pred_total,
        "matched_tp": tp_total,
        "pair_micro_precision": round(float(pair_micro_p), 4),
        "pair_micro_recall": round(float(pair_micro_r), 4),
        "pair_micro_f1": round(float(pair_micro_f1), 4),
        "joint_macro_precision": round(float(joint_macro_p), 4),
        "joint_macro_recall": round(float(joint_macro_r), 4),
        "joint_macro_f1": round(float(joint_macro_f1), 4),
        "mean_f1_Positive": round(float(df_pairs[df_pairs["sentiment"] == "Positive"]["f1"].mean()), 4),
        "mean_f1_Negative": round(float(df_pairs[df_pairs["sentiment"] == "Negative"]["f1"].mean()), 4),
        "mean_f1_Neutral": round(float(df_pairs[df_pairs["sentiment"] == "Neutral"]["f1"].mean()), 4),
    }

    if out_csv:
        os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
        df_pairs.to_csv(out_csv, index=False, encoding="utf-8-sig")

    return summary, df_pairs, pd.DataFrame(confusion_counts).T


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fixed 30-Pair ABSA Evaluator")
    parser.add_argument("--pred_csv", type=str, required=True, help="Path to model prediction CSV")
    parser.add_argument("--model_name", type=str, default="PhoBERT", help="Model identifier")
    parser.add_argument("--out_csv", type=str, default=None, help="Output CSV path for 30-pair breakdown")
    args = parser.parse_args()

    summary, df_pairs, df_conf = evaluate_30_pairs(args.pred_csv, args.model_name, args.out_csv)

    print("=" * 72)
    print(f"FIXED 30-PAIR EVALUATION REPORT — {summary['model']} ({summary['num_reviews']} reviews)")
    print("=" * 72)
    print(f"Matched TP: {summary['matched_tp']} | Predicted Pairs: {summary['pred_pairs']} | Gold Pairs: {summary['gold_pairs']}")
    print(f"Pair Micro-F1  : {summary['pair_micro_f1']*100:.2f}% (P={summary['pair_micro_precision']*100:.2f}%, R={summary['pair_micro_recall']*100:.2f}%)")
    print(f"Joint Macro-F1 : {summary['joint_macro_f1']*100:.2f}% (P={summary['joint_macro_precision']*100:.2f}%, R={summary['joint_macro_recall']*100:.2f}%)")
    print(
        f"Mean Pair F1 by Sentiment -> Positive: {summary['mean_f1_Positive']*100:.2f}% | "
        f"Negative: {summary['mean_f1_Negative']*100:.2f}% | Neutral: {summary['mean_f1_Neutral']*100:.2f}%"
    )
    print("-" * 72)
    print("30-Pair Breakdown (sorted by F1 ascending to highlight weak labels):")
    print(df_pairs.sort_values(by=["f1", "support"], ascending=[True, False]).to_string(index=False))
    print("-" * 72)
    print("Gold Aspect Sentiment -> Predicted Breakdown:")
    print(df_conf.to_string())
    if args.out_csv:
        print(f"\n[SAVED] 30-pair statistics exported to: {args.out_csv}")
