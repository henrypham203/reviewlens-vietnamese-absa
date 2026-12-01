"""Prepare the bundled dashboard from verified Dev predictions and source reviews."""
import json
import csv
from pathlib import Path
import numpy as np
from evaluate import ASPECTS,LABELS,summarize
ROOT=Path(__file__).resolve().parent
def build(npz, reviews, output, text_col="comment", id_col=None):
    with np.load(npz,allow_pickle=False) as data:
        y,z=data["y"],data["logits"]
        sha=str(data["model_sha"].item())
    with open(reviews,encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=len(y) or z.shape!=(*y.shape,4) or not np.isfinite(z).all():
        raise ValueError("Review/logit mismatch")
    pred=z.argmax(-1)
    p=np.exp(z-z.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
    items=[dict(id=r[id_col] if id_col else f"dev:{i:05d}",text=r[text_col],gold=y[i].tolist(),
                pred=pred[i].tolist(),confidence=p[i].max(-1).round(5).astype(float).tolist()) for i,r in enumerate(rows)]
    output.write_text(json.dumps(dict(aspects=ASPECTS,labels=LABELS,model_sha=sha,metrics=summarize(y,pred),reviews=items),
                                 ensure_ascii=False,separators=(',',':')),encoding='utf8')
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reports',type=Path,help='Extracted BamiBERT reports ZIP, including aligned dev_reviews.csv')
    args=ap.parse_args()
    out=ROOT/'web/assets/dev.json'
    if args.reports:
        build(args.reports/'dev_predictions.npz',args.reports/'dev_reviews.csv',out,'review','sample_id')
    else:
        build(next((ROOT/'evidence').rglob('dev_predictions.npz')),ROOT/'data/Dev.csv',out)
