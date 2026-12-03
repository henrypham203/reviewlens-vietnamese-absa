"""Specialize the released BamiBERT task head for FEATURES and PERFORMANCE."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from parent import Head,per_pair

TARGET=(3,5)
class Specialist(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention=nn.Linear(768,1)
        self.hidden=nn.Linear(1536,64)
        self.output=nn.Linear(64,4)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
    def forward(self,h,mask):
        weights=self.attention(h).squeeze(-1).masked_fill(~mask,-1e4).softmax(1)
        local=(weights.unsqueeze(-1)*h).sum(1)
        return self.output(F.gelu(self.hidden(torch.cat((local,h[:,0]),dim=-1))))

class SpecialistHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.parent=Head().requires_grad_(False)
        self.specialists=nn.ModuleList([Specialist(),Specialist()])
    def forward(self,h,mask):
        base=self.parent(h,mask)
        f,p=[m(h,mask) for m in self.specialists]
        return torch.cat((base[:,:3],base[:,3:4]+f[:,None],base[:,4:5],base[:,5:6]+p[:,None],base[:,6:]),1)

def main():
    ap=argparse.ArgumentParser()
    for field in ['data','checkpoint','reference','out']:ap.add_argument(field,type=Path)
    args=ap.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(4)
    rows=json.loads((args.data/'rows.json').read_text());ref=json.loads(args.reference.read_text())
    assert [ref['aspects'][a] for a in TARGET]==['FEATURES','PERFORMANCE']
    tr,dv=[np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ('Train','Dev')]
    assert [rows[i]['text'] for i in dv]==[r['text'] for r in ref['reviews']]
    h=[torch.from_numpy(np.fromfile(args.data/'cache'/f'{i}.f32',np.float32).reshape(-1,768)) for i in range(len(rows))]
    y=torch.tensor([r['new'] if r['split']=='Train' else r['gold'] for r in rows])
    def batch(ids):
        seq=[h[i] for i in ids];n=torch.tensor([len(z) for z in seq])
        return nn.utils.rnn.pad_sequence(seq,batch_first=True),torch.arange(n.max())[None,:]<n[:,None]
    @torch.no_grad()
    def predict(m):
        m.eval();return np.concatenate([m(*batch(ix)).argmax(-1).numpy() for ix in np.array_split(dv,40)])
    state={k[5:]:v for k,v in load_file(str(args.checkpoint)).items() if k.startswith('head.')}
    parent=Head();parent.load_state_dict(state);old=predict(parent);g=y[dv].numpy()
    assert np.array_equal(old,[r['pred'] for r in ref['reviews']]) and np.array_equal(g,[r['gold'] for r in ref['reviews']])
    def metrics(p):
        f=per_pair(g,p).reshape(10,3);both=g[:,TARGET]!=0;guessed=p[:,TARGET]!=0
        return dict(joint=float(f.mean()),target_macro=float(f[list(TARGET)].mean()),target_f1=f[list(TARGET)].tolist(),errors=int((g[:,TARGET]!=p[:,TARGET]).sum()),missed=int((both&~guessed).sum()),spurious=int((~both&guessed).sum()),polarity=int((both&guessed&(g[:,TARGET]!=p[:,TARGET])).sum()),exact_swap=int(((both.sum(1)==1)&(guessed.sum(1)==1)&(both!=guessed).all(1)).sum()))
    results=dict(n_train=len(tr),n_dev=len(dv),baseline=metrics(old),runs=[])
    counts=torch.stack([torch.bincount(y[tr,a],minlength=4) for a in TARGET]);w=(len(tr)/(4*counts.clamp_min(1))).sqrt().clamp_max(5)
    w*=len(tr)/(w*counts).sum(1,keepdim=True)
    for seed in [42,73,101]:
        rng=np.random.default_rng(seed);torch.manual_seed(seed);model=SpecialistHead();model.parent.load_state_dict(state);model.eval()
        opt=torch.optim.AdamW(model.specialists.parameters(),lr=.00025,weight_decay=.01)
        for epoch in range(4):
            order=rng.permutation(tr)
            for off in range(0,len(order),32):
                ix=order[off:off+32];xb=batch(ix);z=model(*xb)[:,TARGET];yy=y[ix][:,TARGET]
                with torch.no_grad():q=parent(*xb)[:,TARGET].softmax(-1)
                loss=(F.cross_entropy(z.transpose(1,2),yy,reduction='none')*w[torch.arange(2),yy]).mean()+.5*F.kl_div(z.log_softmax(-1),q,reduction='none').sum(-1).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(model.specialists.parameters(),1);opt.step()
        p=predict(model);assert np.array_equal(np.delete(p,TARGET,axis=1),np.delete(old,TARGET,axis=1))
        results['runs'].append(dict(seed=seed,**metrics(p)))
        if seed==42:
            save_file(model.state_dict(),str(args.out/'specialist.safetensors'))
            torch.onnx.export(model,batch(dv[:2]),str(args.out/'specialist.onnx'),opset_version=17,input_names=['hidden','mask'],output_names=['logits'],dynamic_axes={'hidden':{0:'batch',1:'length'},'mask':{0:'batch',1:'length'},'logits':{0:'batch'}})
            np.save(args.out/'dev.npy',p)
            diffs=[]
            for _ in range(1000):
                j=rng.integers(0,len(g),len(g));diffs.append((per_pair(g[j],p[j])-per_pair(g[j],old[j])).mean())
            results['joint_delta_ci95']=np.percentile(diffs,[2.5,97.5]).tolist()
            with (args.out/'changes.csv').open('w',newline='',encoding='utf-8-sig') as fh:
                wr=csv.writer(fh);wr.writerow(['row','aspect','gold','parent','specialist','review'])
                for i,a in zip(*np.where(old!=p)):
                    wr.writerow([i,ref['aspects'][a],*[ref['labels'][k] for k in [g[i,a],old[i,a],p[i,a]]],rows[dv[i]]['text']])
    (args.out/'results.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__':main()
