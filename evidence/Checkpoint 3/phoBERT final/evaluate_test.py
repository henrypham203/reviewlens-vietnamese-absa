import argparse
import re
import yaml
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from pyvi import ViTokenizer
from sklearn.metrics import f1_score, precision_score, recall_score, precision_recall_fscore_support

ASPECTS = [
    "SCREEN", "CAMERA", "FEATURES", "BATTERY", "PERFORMANCE",
    "STORAGE", "DESIGN", "PRICE", "GENERAL", "SER&ACC"
]
SENTIMENTS = ["Positive", "Negative", "Neutral"]
PAIR_LABELS = [(a, s) for a in ASPECTS for s in SENTIMENTS]


def parse_labels(label_string, aspects, sentiment_map):
    aspect_target = [0.0] * len(aspects)
    sentiment_target = [-100] * len(aspects)
    if pd.isna(label_string):
        return aspect_target, sentiment_target
    for m in re.findall(r"\{(.*?)\}", str(label_string)):
        if "#" in m:
            aspect, sentiment = [x.strip() for x in m.split("#", 1)]
            if aspect in aspects and sentiment in sentiment_map:
                idx = aspects.index(aspect)
                aspect_target[idx] = 1.0
                sentiment_target[idx] = sentiment_map[sentiment]
    return aspect_target, sentiment_target


class UITViSFDDataset(Dataset):
    def __init__(self, csv_path, tokenizer, max_length, aspects, sentiment_map):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.aspects = aspects
        self.sentiment_map = sentiment_map

        self.segmented_texts = [
            ViTokenizer.tokenize(str(text)) for text in self.df["comment"].fillna("")
        ]
        self.aspect_targets = []
        self.sentiment_targets = []
        for lbl in self.df["label"]:
            a_t, s_t = parse_labels(lbl, self.aspects, self.sentiment_map)
            self.aspect_targets.append(a_t)
            self.sentiment_targets.append(s_t)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        encoding = self.tokenizer(
            self.segmented_texts[idx],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "aspect_target": torch.tensor(self.aspect_targets[idx], dtype=torch.float),
            "sentiment_target": torch.tensor(self.sentiment_targets[idx], dtype=torch.long)
        }


class PhoBERT_TwoHead_ABSA(nn.Module):
    def __init__(self, model_name="vinai/phobert-base-v2", num_aspects=10, num_sentiments=3, dropout=0.1):
        super().__init__()
        self.phobert = AutoModel.from_pretrained(model_name)
        hidden_size = self.phobert.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.aspect_head = nn.Linear(hidden_size, num_aspects)
        self.sentiment_head = nn.Linear(hidden_size, num_aspects * num_sentiments)
        self.num_aspects = num_aspects
        self.num_sentiments = num_sentiments

    def forward(self, input_ids, attention_mask):
        outputs = self.phobert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = self.dropout(outputs.last_hidden_state[:, 0, :])
        aspect_logits = self.aspect_head(cls_output)
        sentiment_logits = self.sentiment_head(cls_output).view(-1, self.num_aspects, self.num_sentiments)
        return aspect_logits, sentiment_logits


def compute_absa_metrics(aspect_targets, aspect_probs, sentiment_targets, sentiment_logits, aspect_names, threshold=0.5):
    if isinstance(threshold, dict):
        th_vec = np.array([float(threshold[a]) for a in aspect_names], dtype=float)
    else:
        th_vec = float(threshold)

    aspect_preds = (aspect_probs >= th_vec).astype(int)
    aspect_macro_p = precision_score(aspect_targets, aspect_preds, average="macro", zero_division=0)
    aspect_macro_r = recall_score(aspect_targets, aspect_preds, average="macro", zero_division=0)
    aspect_macro_f1 = f1_score(aspect_targets, aspect_preds, average="macro", zero_division=0)

    aspect_micro_p = precision_score(aspect_targets, aspect_preds, average="micro", zero_division=0)
    aspect_micro_r = recall_score(aspect_targets, aspect_preds, average="micro", zero_division=0)
    aspect_micro_f1 = f1_score(aspect_targets, aspect_preds, average="micro", zero_division=0)

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        aspect_targets, aspect_preds, average=None, zero_division=0
    )

    sentiment_preds = np.argmax(sentiment_logits, axis=-1)
    valid_mask = (sentiment_targets != -100)
    if valid_mask.sum() > 0:
        y_true_sent = sentiment_targets[valid_mask]
        y_pred_sent = sentiment_preds[valid_mask]
        sent_macro_p = precision_score(y_true_sent, y_pred_sent, average="macro", zero_division=0)
        sent_macro_r = recall_score(y_true_sent, y_pred_sent, average="macro", zero_division=0)
        sent_macro_f1 = f1_score(y_true_sent, y_pred_sent, average="macro", zero_division=0)
        sent_micro_f1 = f1_score(y_true_sent, y_pred_sent, average="micro", zero_division=0)
    else:
        sent_macro_p = sent_macro_r = sent_macro_f1 = sent_micro_f1 = 0.0

    tp = fp = fn = 0
    for i in range(aspect_targets.shape[0]):
        gold_pairs = {
            (j, int(sentiment_targets[i, j]))
            for j in range(len(aspect_names))
            if aspect_targets[i, j] == 1 and sentiment_targets[i, j] != -100
        }
        pred_pairs = {
            (j, int(sentiment_preds[i, j]))
            for j in range(len(aspect_names))
            if aspect_preds[i, j] == 1
        }
        tp += len(gold_pairs & pred_pairs)
        fp += len(pred_pairs - gold_pairs)
        fn += len(gold_pairs - pred_pairs)

    pair_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    pair_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    pair_f1 = 2 * pair_p * pair_r / (pair_p + pair_r) if (pair_p + pair_r) > 0 else 0.0

    per_aspect_dict = {
        aspect_names[i]: {
            "threshold": float(threshold[aspect_names[i]]) if isinstance(threshold, dict) else float(threshold),
            "precision": float(per_p[i]),
            "recall": float(per_r[i]),
            "f1": float(per_f1[i]),
            "support": int(per_sup[i])
        }
        for i in range(len(aspect_names))
    }

    return {
        "aspect_macro_precision": float(aspect_macro_p),
        "aspect_macro_recall": float(aspect_macro_r),
        "aspect_macro_f1": float(aspect_macro_f1),
        "aspect_micro_precision": float(aspect_micro_p),
        "aspect_micro_recall": float(aspect_micro_r),
        "aspect_micro_f1": float(aspect_micro_f1),
        "sent_macro_precision": float(sent_macro_p),
        "sent_macro_recall": float(sent_macro_r),
        "sent_macro_f1": float(sent_macro_f1),
        "sent_micro_f1": float(sent_micro_f1),
        "pair_precision": float(pair_p),
        "pair_recall": float(pair_r),
        "pair_f1": float(pair_f1),
        "per_aspect": per_aspect_dict
    }


def compute_30_pair_stats(y_true_asp, y_prob_asp, y_true_sent, y_pred_sent, aspects, tuned_thresholds, out_csv):
    n = y_true_asp.shape[0]
    y_true_30 = np.zeros((n, 30), dtype=int)
    y_pred_30 = np.zeros((n, 30), dtype=int)

    for i in range(n):
        for j, asp in enumerate(aspects):
            if y_true_asp[i, j] == 1 and int(y_true_sent[i, j]) in (0, 1, 2):
                y_true_30[i, j * 3 + int(y_true_sent[i, j])] = 1
            if float(y_prob_asp[i, j]) >= float(tuned_thresholds[asp]):
                y_pred_30[i, j * 3 + int(y_pred_sent[i, j])] = 1

    pair_micro_f1 = f1_score(y_true_30, y_pred_30, average="micro", zero_division=0)
    joint_macro_f1 = f1_score(y_true_30, y_pred_30, average="macro", zero_division=0)
    p_arr, r_arr, f1_arr, sup_arr = precision_recall_fscore_support(y_true_30, y_pred_30, average=None, zero_division=0)

    rows = []
    for k, (asp, sent) in enumerate(PAIR_LABELS):
        tp = int(((y_true_30[:, k] == 1) & (y_pred_30[:, k] == 1)).sum())
        fp = int(((y_true_30[:, k] == 0) & (y_pred_30[:, k] == 1)).sum())
        fn = int(((y_true_30[:, k] == 1) & (y_pred_30[:, k] == 0)).sum())
        rows.append({
            "model": "PhoBERT_Test",
            "pair": f"{asp}#{sent}",
            "aspect": asp,
            "sentiment": sent,
            "support": int(sup_arr[k]),
            "pred_count": int(y_pred_30[:, k].sum()),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "total_errors": fp + fn,
            "precision": round(float(p_arr[k]), 4),
            "recall": round(float(r_arr[k]), 4),
            "f1": round(float(f1_arr[k]), 4),
        })
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    return float(pair_micro_f1), float(joint_macro_f1)


def plot_f1_by_aspect(df_metrics, out_png):
    aspect_df = df_metrics[~df_metrics["category"].str.startswith("OVERALL_")].copy()
    aspects = aspect_df["category"].tolist()
    f1_scores = (aspect_df["f1"] * 100.0).tolist()
    supports = aspect_df["support"].tolist()

    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(aspects, f1_scores, color="#2b5c8f", width=0.62, edgecolor="#1b3b5c")
    mean_f1 = float(np.mean(f1_scores))
    ax.axhline(mean_f1, color="#d9534f", linestyle="--", linewidth=1.4, label=f"Macro-F1: {mean_f1:.2f}%")

    for bar, score, sup in zip(bars, f1_scores, supports):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.2,
            f"{score:.1f}%\n(n={sup})",
            ha="center",
            va="bottom",
            fontsize=8.5
        )

    ax.set_ylim(0, 108)
    ax.set_ylabel("F1-Score (%)", fontsize=10.5)
    ax.set_title("PhoBERT Test Set Aspect Detection F1-Score by Aspect (Tuned Dev Thresholds)", fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(loc="lower right", frameon=True)
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def run_test_evaluation(
    ckpt_path="best_model.pt",
    config_path="phobert_best.yaml",
    test_csv="Test.csv",
    out_metrics_csv="phobert_test_metrics.csv",
    out_pred_csv="phobert_test.csv",
    out_30pairs_csv="phobert_test_30pairs_stats.csv",
    out_fig_png="phobert_f1_by_aspect.png"
):
    with open(config_path, "r", encoding="utf-8") as f:
        best_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    aspects = best_cfg["data"]["aspects"]
    sentiment_map = best_cfg["data"]["sentiment_map"]
    inv_sentiment_map = {v: k for k, v in sentiment_map.items()}
    tuned_thresholds = best_cfg["best_checkpoint"]["tuned_thresholds"]

    tokenizer = AutoTokenizer.from_pretrained(best_cfg["model"]["name"])
    test_dataset = UITViSFDDataset(
        csv_path=test_csv,
        tokenizer=tokenizer,
        max_length=best_cfg["data"]["max_length"],
        aspects=aspects,
        sentiment_map=sentiment_map
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=best_cfg["data"]["batch_size"],
        shuffle=False,
        num_workers=best_cfg["data"].get("num_workers", 2)
    )

    model = PhoBERT_TwoHead_ABSA(
        model_name=best_cfg["model"]["name"],
        num_aspects=best_cfg["model"]["num_aspects"],
        num_sentiments=best_cfg["model"]["num_sentiments"],
        dropout=best_cfg["model"]["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    all_asp_targets, all_asp_probs = [], []
    all_sent_targets, all_sent_logits = [], []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                asp_logits, sent_logits = model(input_ids=input_ids, attention_mask=attention_mask)
            all_asp_targets.append(batch["aspect_target"].numpy())
            all_asp_probs.append(torch.sigmoid(asp_logits).cpu().numpy())
            all_sent_targets.append(batch["sentiment_target"].numpy())
            all_sent_logits.append(sent_logits.cpu().numpy())

    y_true_asp = np.vstack(all_asp_targets)
    y_prob_asp = np.vstack(all_asp_probs)
    y_true_sent = np.vstack(all_sent_targets)
    y_logit_sent = np.vstack(all_sent_logits)
    y_pred_sent = np.argmax(y_logit_sent, axis=-1)

    default_res = compute_absa_metrics(y_true_asp, y_prob_asp, y_true_sent, y_logit_sent, aspects, threshold=0.50)
    tuned_res = compute_absa_metrics(y_true_asp, y_prob_asp, y_true_sent, y_logit_sent, aspects, threshold=tuned_thresholds)

    metric_rows = [
        {
            "category": "OVERALL_ASPECT_DEFAULT_TH_0.5",
            "threshold": 0.50,
            "precision": round(default_res["aspect_macro_precision"], 4),
            "recall": round(default_res["aspect_macro_recall"], 4),
            "f1": round(default_res["aspect_macro_f1"], 4),
            "micro_precision": round(default_res["aspect_micro_precision"], 4),
            "micro_recall": round(default_res["aspect_micro_recall"], 4),
            "micro_f1": round(default_res["aspect_micro_f1"], 4),
            "support": int(y_true_asp.sum())
        },
        {
            "category": "OVERALL_ASPECT_TUNED_TH",
            "threshold": np.nan,
            "precision": round(tuned_res["aspect_macro_precision"], 4),
            "recall": round(tuned_res["aspect_macro_recall"], 4),
            "f1": round(tuned_res["aspect_macro_f1"], 4),
            "micro_precision": round(tuned_res["aspect_micro_precision"], 4),
            "micro_recall": round(tuned_res["aspect_micro_recall"], 4),
            "micro_f1": round(tuned_res["aspect_micro_f1"], 4),
            "support": int(y_true_asp.sum())
        },
        {
            "category": "OVERALL_MASKED_SENTIMENT_GOLD_ASPECTS",
            "threshold": np.nan,
            "precision": round(tuned_res["sent_macro_precision"], 4),
            "recall": round(tuned_res["sent_macro_recall"], 4),
            "f1": round(tuned_res["sent_macro_f1"], 4),
            "micro_precision": np.nan,
            "micro_recall": np.nan,
            "micro_f1": round(tuned_res["sent_micro_f1"], 4),
            "support": int((y_true_sent != -100).sum())
        },
        {
            "category": "OVERALL_END_TO_END_PAIR_TUNED_TH",
            "threshold": np.nan,
            "precision": round(tuned_res["pair_precision"], 4),
            "recall": round(tuned_res["pair_recall"], 4),
            "f1": round(tuned_res["pair_f1"], 4),
            "micro_precision": np.nan,
            "micro_recall": np.nan,
            "micro_f1": round(tuned_res["pair_f1"], 4),
            "support": int(y_true_asp.sum())
        }
    ]

    for asp in aspects:
        info = tuned_res["per_aspect"][asp]
        metric_rows.append({
            "category": asp,
            "threshold": info["threshold"],
            "precision": round(info["precision"], 4),
            "recall": round(info["recall"], 4),
            "f1": round(info["f1"], 4),
            "micro_precision": np.nan,
            "micro_recall": np.nan,
            "micro_f1": np.nan,
            "support": info["support"]
        })

    df_metrics = pd.DataFrame(metric_rows)
    df_metrics.to_csv(out_metrics_csv, index=False)

    raw_df = test_dataset.df
    pred_rows = []
    for i in range(len(raw_df)):
        row_dict = {
            "id": raw_df.iloc[i]["id"] if "id" in raw_df.columns else i,
            "comment": raw_df.iloc[i]["comment"],
            "gold_label": raw_df.iloc[i]["label"]
        }
        pred_pairs = []
        for j, asp in enumerate(aspects):
            prob = float(y_prob_asp[i, j])
            th = float(tuned_thresholds[asp])
            row_dict[f"{asp}_prob"] = round(prob, 4)
            if prob >= th:
                sent_str = inv_sentiment_map[int(y_pred_sent[i, j])]
                row_dict[f"{asp}_pred"] = sent_str
                pred_pairs.append(f"{{{asp}#{sent_str}}}")
            else:
                row_dict[f"{asp}_pred"] = "NONE"
        row_dict["pred_label"] = ";".join(pred_pairs) + (";" if pred_pairs else "")
        pred_rows.append(row_dict)

    df_preds = pd.DataFrame(pred_rows)
    df_preds.to_csv(out_pred_csv, index=False, encoding="utf-8-sig")

    plot_f1_by_aspect(df_metrics, out_fig_png)
    pair_micro_f1, joint_macro_f1 = compute_30_pair_stats(
        y_true_asp, y_prob_asp, y_true_sent, y_pred_sent, aspects, tuned_thresholds, out_30pairs_csv
    )

    print("=" * 72)
    print(f"PHOBERT FINAL TEST EVALUATION ({len(raw_df)} reviews)")
    print("=" * 72)
    print(df_metrics.to_string(index=False))
    print("-" * 72)
    print(f"Test Pair Micro-F1  : {pair_micro_f1*100:.2f}%")
    print(f"Test Joint Macro-F1 : {joint_macro_f1*100:.2f}%")
    print(f"[SAVED] {out_metrics_csv}")
    print(f"[SAVED] {out_pred_csv}")
    print(f"[SAVED] {out_30pairs_csv}")
    print(f"[SAVED] {out_fig_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Standalone Flat PhoBERT Test Evaluation")
    parser.add_argument("--ckpt_path", type=str, default="best_model.pt")
    parser.add_argument("--config_path", type=str, default="phobert_best.yaml")
    parser.add_argument("--test_csv", type=str, default="Test.csv")
    parser.add_argument("--out_metrics_csv", type=str, default="phobert_test_metrics.csv")
    parser.add_argument("--out_pred_csv", type=str, default="phobert_test.csv")
    parser.add_argument("--out_30pairs_csv", type=str, default="phobert_test_30pairs_stats.csv")
    parser.add_argument("--out_fig_png", type=str, default="phobert_f1_by_aspect.png")
    args = parser.parse_args()

    run_test_evaluation(
        ckpt_path=args.ckpt_path,
        config_path=args.config_path,
        test_csv=args.test_csv,
        out_metrics_csv=args.out_metrics_csv,
        out_pred_csv=args.out_pred_csv,
        out_30pairs_csv=args.out_30pairs_csv,
        out_fig_png=args.out_fig_png
    )