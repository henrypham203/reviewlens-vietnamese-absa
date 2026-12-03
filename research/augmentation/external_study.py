"""Compare matched replay, external-label adaptation, and external plus synthetic."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from safetensors.torch import load_file,save_file
from experiment import Head,per_pair

def main():
    ap=argparse.ArgumentParser();ap.add_argument('checkpoint');args=ap.parse_args()
    torch.set_num_threads(3)
    rows=json.loads(Path('rows.json').read_text());splits={}
    for i,r in enumerate(rows):splits.setdefault(r['split'],[]).append(i)
    real,ext,synt,dev,audit=[np.array(splits[k]) for k in ['Train','external_train','synthetic','Dev','external_audit']]
    h=[torch.from_numpy(np.fromfile(f'cache/{i}.f32',dtype=np.float32).reshape(-1,768)) for i in range(len(rows))]
    y=torch.tensor([r['gold'] for r in rows]);idx=torch.arange(10)
    counts=torch.stack([torch.bincount(y[real,a],minlength=4) for a in idx])
    w=(len(real)/(4*counts.clamp_min(1))).sqrt().clamp_max(5);w*=len(real)/(w*counts).sum(1,keepdims=True)
    def batch(ii):
        lens=torch.tensor([len(h[i]) for i in ii]);return pad_sequence([h[i] for i in ii],batch_first=True),torch.arange(lens.max())[None,:]<lens[:,None]
    state={k[5:]:v for k,v in load_file(args.checkpoint).items() if k.startswith('head.')}
    teacher=Head().eval();teacher.load_state_dict(state)
    def test(model,ii):
        model.eval()
        with torch.no_grad():return np.concatenate([model(*batch(ii[i:i+32])).argmax(-1).numpy() for i in range(0,len(ii),32)])
    def audit_metrics(pred):
        g=y[audit].numpy();mask=g>=0
        return dict(known_decisions=int(mask.sum()),correct=int(((g==pred)&mask).sum()),known_accuracy=float((g[mask]==pred[mask]).mean()),coverage=float((pred[mask]!=0).mean()))
    gd=y[dev].numpy();baseline=test(teacher,dev);audit_pred=test(teacher,audit)
    results=dict(parent_real_dev=float(per_pair(gd,baseline).mean()),parent_external=audit_metrics(audit_pred),runs=[])
    np.save('audit-parent.npy',audit_pred)
    for seed in [42,73,101]:
        for arm in ['replay','external','combined']:
            rng=np.random.default_rng(seed);torch.manual_seed(seed);model=Head();model.load_state_dict(state)
            opt=torch.optim.AdamW(model.parameters(),lr=0.000035,weight_decay=.01)
            for epoch in range(2):
                model.train()
                core=rng.permutation(real);e=rng.permutation(ext);s=rng.permutation(synt)
                er=rng.choice(real,len(ext),replace=False);sr=rng.choice(real,len(synt),replace=False)
                seq=rng.permutation(np.concatenate([core,e if arm!='replay' else er,s if arm=='combined' else sr]))
                for off in range(0,len(seq),32):
                    ids=seq[off:off+32];inp=batch(ids);yy=y[ids];known=yy>=0;safe=yy.clamp_min(0)
                    z=model(*inp);ce=F.cross_entropy(z.transpose(1,2),safe,reduction='none')
                    # Fixed denominator across arms; no invented NONE target.
                    loss=(ce*w[idx,safe]*known).mean()
                    with torch.no_grad():probs=teacher(*inp).softmax(-1)
                    loss+=0.5*F.kl_div(z.log_softmax(-1),probs,reduction='none').sum(-1).mean()
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            p=test(model,dev);pa=test(model,audit)
            res=dict(seed=seed,arm=arm,dev_joint=float(per_pair(gd,p).mean()),external=audit_metrics(pa))
            results['runs'].append(res);print(res,flush=True)
            if seed==42:
                save_file(model.state_dict(),f'ext-{arm}-seed42.safetensors')
                np.save(f'audit-{arm}.npy',pa);np.save(f'dev-{arm}.npy',p)
    for arm in ['replay','external','combined']:
        p=np.load(f'dev-{arm}.npy');rng=np.random.default_rng(810)
        gains=[]
        for _ in range(1000):
            ii=rng.integers(0,len(dev),len(dev));gains.append((per_pair(gd[ii],p[ii])-per_pair(gd[ii],baseline[ii])).mean())
        results[arm+'_delta_95']=np.percentile(gains,[2.5,97.5]).tolist()
    Path('external-results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
