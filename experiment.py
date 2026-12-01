"""Compare a global Neutral decision offset on held-out Dev folds."""
import argparse
import json
from pathlib import Path
import numpy as np
from evaluate import summarize

GRID = (0., -.25, .25, -.5, .5, -.75, .75, -1., 1.)
def decode(logits, offset):
    scores = logits.copy()
    scores[:, :, 2] += offset
    return scores.argmax(-1)

def experiment(path):
    with np.load(path, allow_pickle=False) as data:
        z, y, sha = data['logits'], data['y'], str(data['model_sha'].item())
    if z.shape != (*y.shape, 4) or not np.isfinite(z).all():
        raise ValueError("Invalid prediction file")
    def score(indices, offset):
        return summarize(y[indices], decode(z[indices], offset))['joint_macro_f1_30']
    ids = np.arange(len(y))
    groups = np.array_split(np.random.default_rng(42).permutation(ids), 5)
    predictions = np.empty_like(y)
    folds = []
    for val in groups:
        fit = np.setdiff1d(ids, val)
        offset = max(GRID, key=lambda x: score(fit, x))
        predictions[val] = decode(z[val], offset)
        folds.append(dict(reviews=len(val), neutral_offset=offset, baseline=score(val,0), adjusted=score(val,offset)))
    return dict(model_sha256=sha, seed=42, grid=GRID, folds=folds, baseline=score(ids,0),
                pooled_oof=summarize(y,predictions)['joint_macro_f1_30'],
                comment="Review-level cross-fitting of the decoder only. Encoder previously selected on Dev. Test unused.")
if __name__ == '__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('npz', type=Path)
    args=ap.parse_args()
    print(json.dumps(experiment(args.npz), indent=2))
