"""Paired continuation from the deployed BamiBERT head using cached WASM states."""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.keys=nn.Sequential(nn.Linear(768,160),nn.Tanh(),nn.Linear(160,10))
        self.h=nn.Sequential(nn.Linear(1536,320),nn.GELU(),nn.LayerNorm(320),nn.Dropout(.15))
        self.w=nn.Parameter(torch.empty(10,320,4));self.bias=nn.Parameter(torch.zeros(10,4))
    def forward(self,h,mask):
        att=self.keys(h).masked_fill(~mask.unsqueeze(-1),-1e4).softmax(1)
        z=self.h(torch.cat([att.transpose(1,2)@h,h[:,:1].expand(-1,10,-1)],-1))
        return (z.unsqueeze(-1)*self.w).sum(2)+self.bias

def per_pair(g,p):
    truth=g[:,:,None]==np.arange(1,4)
    pred=p[:,:,None]==np.arange(1,4)
    return (2*(truth&pred).sum(0)/np.maximum(1,truth.sum(0)+pred.sum(0))).flatten()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('checkpoint');parser.add_argument('dev_predictions')
    args=parser.parse_args()
    torch.set_num_threads(3)
    rows=json.loads(Path('rows.json').read_text()); partitions={}
    for i,r in enumerate(rows):partitions.setdefault(r['split'],[]).append(i)
    real,synth,dev=(np.array(partitions[k]) for k in ('Train','synthetic','Dev'))
    hidden=[torch.from_numpy(np.fromfile(f'cache/{i}.f32',np.float32).reshape(-1,768)) for i in range(len(rows))]
    ys=torch.tensor([r['gold'] for r in rows])
    def batch(ids):
        ls=torch.tensor([len(hidden[i]) for i in ids]);return nn.utils.rnn.pad_sequence([hidden[i] for i in ids],batch_first=True),torch.arange(ls.max())[None,:]<ls[:,None]
    def infer(net,ids):
        net.eval()
        with torch.no_grad():return np.concatenate([net(*batch(ids[i:i+32])).argmax(-1).numpy() for i in range(0,len(ids),32)])
    state={k[5:]:v for k,v in load_file(args.checkpoint).items() if k.startswith('head.')}
    gold=ys[dev].numpy()
    archive=json.loads(Path(args.dev_predictions).read_text())
    assert [rows[i]['text'] for i in dev]==[r['text'] for r in archive['reviews']]
    assert np.array_equal(gold,[r['gold'] for r in archive['reviews']])
    parent=np.array([r['pred'] for r in archive['reviews']])
    net=Head();net.load_state_dict(state)
    baseline=infer(net,dev)
    if not np.array_equal(baseline,parent): raise RuntimeError(f'{(baseline!=parent).sum()} parent prediction mismatches')
    weights=(len(real)/(4*torch.stack([torch.bincount(ys[real,a],minlength=4) for a in range(10)]).clamp_min(1))).sqrt().clamp_max(5)
    sums=(weights*torch.stack([torch.bincount(ys[real,a],minlength=4) for a in range(10)])).sum(1)
    weights*=len(real)/sums[:,None]
    summary=[];primary={}
    for seed in [42,73,101]:
        for arm in ['real','augmented']:
            torch.manual_seed(seed);model=Head();model.load_state_dict(state)
            opt=torch.optim.AdamW(model.parameters(),lr=0.00006,weight_decay=.01)
            rng=np.random.default_rng(seed)
            for epoch in range(1,3):
                model.train()
                original=rng.permutation(real);extras=rng.permutation(synth);controls=rng.choice(real,len(synth),replace=False)
                schedule=np.concatenate((original,extras if arm=='augmented' else controls))
                schedule=rng.permutation(schedule)
                for start in range(0,len(schedule),32):
                    ids=schedule[start:start+32];z=model(*batch(ids));y=ys[ids]
                    loss=(F.cross_entropy(z.transpose(1,2),y,reduction='none')*weights[torch.arange(10),y]).mean()
                    opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            p=infer(model,dev)
            score=float(per_pair(gold,p).mean());summary.append(dict(seed=seed,arm=arm,dev_f1=score));print(seed,arm,score,flush=True)
            if seed==42:
                primary[arm]=p
                save_file(model.state_dict(),f'{arm}-seed42.safetensors')
    boot=np.random.default_rng(421).integers(0,len(dev),size=(1000,len(dev)))
    def interval(p,q):
        diffs=[(per_pair(gold[i],p[i])-per_pair(gold[i],q[i])).mean() for i in boot]
        return list(map(float,np.percentile(diffs,[2.5,97.5])))
    contrasts={k:interval(primary['augmented'],q) for k,q in [('parent',parent),('real',primary['real'])]}
    pairs={k:per_pair(gold,v) for k,v in [('parent',parent),*primary.items()]}
    with open('dev-comparison.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['aspect','sentiment','support',*pairs])
        for a,name in enumerate(archive['aspects']):
            for c,s in enumerate(archive['labels'][1:],1):
                w.writerow([name,s,int((gold[:,a]==c).sum()),*[v[a*3+c-1] for v in pairs.values()]])
    result=dict(parent_sha=archive['model_sha'],parent_dev=float(pairs['parent'].mean()),train_replay=len(real),synthetic=len(synth),dev_reviews=len(dev),runs=summary,paired_review_bootstrap_delta_95=contrasts)
    Path('results.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
