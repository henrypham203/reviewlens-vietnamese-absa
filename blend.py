"""Cross-fit the weight of independent Train-only lexical evidence on Dev."""
import json
from pathlib import Path
import numpy as np
from evaluate import summarize
from train_cpu import main as train_lexical
ROOT=Path(__file__).resolve().parent
def main():
    cpu,y=train_lexical()
    with np.load(next((ROOT/'evidence').rglob('dev_predictions.npz'))) as data:
        z,sha=data['logits'],str(data['model_sha'].item())
        assert np.array_equal(y,data['y']), 'Different Dev review ordering'
    grid=(0.,0.125,0.25,0.5,1.)
    def score(ids,w):
        return summarize(y[ids],(z[ids]+w*cpu[ids]).argmax(-1))['joint_macro_f1_30']
    ids=np.arange(len(y))
    oof=np.empty_like(y)
    folds=[]
    for val in np.array_split(np.random.default_rng(42).permutation(ids),5):
        fit=np.setdiff1d(ids,val)
        w=max(grid,key=lambda weight:score(fit,weight))
        oof[val]=(z[val]+w*cpu[val]).argmax(-1)
        folds.append(dict(weight=w,n=len(val),baseline=score(val,0),blend=score(val,w)))
    report=dict(baseline=score(ids,0),pooled_oof=summarize(y,oof)['joint_macro_f1_30'],
                folds=folds,grid=grid,seed=42,model_sha=sha,
                full_dev_selected_weight=max(grid,key=lambda w:score(ids,w)),
                note='Exploratory Dev decoder cross-validation. No Test inference.')
    (ROOT/'reports/blend_cv.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
