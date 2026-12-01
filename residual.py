"""Cross-fit a regularized aspect-aware offset on frozen BamiBERT logits."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from evaluate import summarize,ASPECTS,LABELS

def fit(z,y):
    # Smooth fixed-30 macro-F1. Shrink all aspect offsets toward zero.
    truth=np.eye(4)[y]
    def objective(flat):
        bias=flat.reshape(10,4)
        l=z+bias
        p=np.exp(l-l.max(-1,keepdims=True));p/=p.sum(-1,keepdims=True)
        tp=(p*truth).sum(0)
        den=np.maximum((p+truth).sum(0),1e-8)
        f=2*tp/den
        df=2*(truth*den-tp)/den**2
        df[:,:,0]=0
        grad=(p*(df-(df*p).sum(-1,keepdims=True))).sum(0)
        return -f[:,1:].mean()+.05*np.mean(bias**2),(-grad/30+.1*bias/40).ravel()
    result=minimize(objective,np.zeros(40),jac=True,method='L-BFGS-B',bounds=[(-1.5,1.5)]*40)
    if not result.success:raise RuntimeError(result.message)
    return result.x.reshape(10,4)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('npz',type=Path);ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    with np.load(args.npz,allow_pickle=False) as data:
        y,z,sha=data['y'],data['logits'],str(data['model_sha'].item())
    ids=np.arange(len(y));oof=np.empty_like(y);folds=[]
    for val in np.array_split(np.random.default_rng(42).permutation(ids),5):
        tr=np.setdiff1d(ids,val);bias=fit(z[tr],y[tr])
        oof[val]=(z[val]+bias).argmax(-1)
        folds.append(dict(n=len(val),baseline=summarize(y[val],z[val].argmax(-1))['joint_macro_f1_30'],
                          adjusted=summarize(y[val],oof[val])['joint_macro_f1_30']))
    report=dict(model_sha256=sha,aspects=ASPECTS,labels=LABELS,baseline=summarize(y,z.argmax(-1))['joint_macro_f1_30'],
                pooled_oof=summarize(y,oof)['joint_macro_f1_30'],folds=folds,seed=42,
                full_dev_bias=fit(z,y).tolist(),note="Exploratory Dev only; full_dev_bias fitted after OOF assessment.")
    args.out.write_text(json.dumps(report,indent=2))
if __name__=='__main__':main()
