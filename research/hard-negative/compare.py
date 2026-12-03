"""Paired hard-negative replay. Run from hard-negative/ after mine.py."""
import csv,json,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
from mine import Head,make_batch,probs,weights
from experiment import per_pair

def main():
    torch.set_num_threads(4)
    rows=json.load(open('../augmentation/rows.json'));release=json.load(open('../run/release.json'))
    h=[torch.from_numpy(np.fromfile(f'../augmentation/cache/{i}.f32',np.float32).reshape(-1,768)) for i in range(len(rows))]
    y=torch.tensor([r['gold'] for r in rows]);real,dev,audit=(np.array([i for i,r in enumerate(rows) if r['split']==k]) for k in ('Train','Dev','external_audit'))
    state={k[5:]:v for k,v in load_file('../run/selected.safetensors').items() if k.startswith('head.')}
    teacher=Head();teacher.load_state_dict(state);pp=probs(teacher,h,real).numpy();oo=np.load('oof.npy');folds=np.load('folds.npy')
    g=y[real].numpy();c=oo.argmax(-1);confidence=np.minimum(oo.max(-1),pp.max(-1))
    valid=(c!=0)&(c!=g)&(c==pp.argmax(-1))&(confidence>=.5)
    ranked=np.argsort(-np.where(valid,confidence,-1).max(1),kind='stable')
    hard=[];counts=np.zeros(10,int)
    with open('mined.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['train_id','fold','aspect','gold','wrong_prediction','oof_probability','parent_probability','text'])
        for j in ranked:
            candidates=np.where(valid[j]&(counts<24))[0]
            if not len(candidates):continue
            a=candidates[confidence[j,candidates].argmax()];i=real[j];label=c[j,a]
            hard.append(i);counts[a]+=1
            w.writerow([rows[i]['id'],folds[j],release['aspects'][a],release['labels'][g[j,a]],release['labels'][label],oo[j,a,label],pp[j,a,label],rows[i]['text']])
    if '--reviewed' in sys.argv:
        selected={r['train_id'] for r in csv.DictReader(open('reviewed.csv'))}
        hard=[i for i in hard if rows[i]['id'] in selected]
        assert len(hard)==len(selected)
    assert hard
    print('mined',len(hard),counts,flush=True)
    gold=y[dev].numpy();ga=y[audit].numpy();known=ga>=0
    baseline=probs(teacher,h,dev).argmax(-1).numpy();pa=probs(teacher,h,audit).argmax(-1).numpy()
    assert np.array_equal(baseline,[r['pred'] for r in json.load(open('../run/dev-web.json'))['reviews']])
    predictions={'parent':baseline};weight=weights(y[real]);summary={'n_mined':len(hard),'parent':float(per_pair(gold,baseline).mean()),'external_parent_correct':int((pa[known]==ga[known]).sum()),'external_known':int(known.sum()),'runs':[]}
    for seed in [42,73,101]:
        for arm in ['random','hard']:
            torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Head();model.load_state_dict(state)
            opt=torch.optim.AdamW(model.parameters(),lr=.000035,weight_decay=.01)
            for epoch in range(2):
                model.train();control=rng.choice(real,len(hard),replace=False)
                extra=control if arm=='random' else hard
                schedule=rng.permutation(np.concatenate([real,extra]))
                for off in range(0,len(schedule),32):
                    ix=schedule[off:off+32];xb=make_batch(h,ix);z=model(*xb);target=y[ix]
                    ce=(F.cross_entropy(z.transpose(1,2),target,reduction='none')*weight[torch.arange(10),target]).mean()
                    with torch.no_grad():p=teacher(*xb).softmax(-1)
                    loss=ce+.5*F.kl_div(z.log_softmax(-1),p,reduction='none').sum(-1).mean()
                    opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
            pred=probs(model,h,dev).argmax(-1).numpy();ext=probs(model,h,audit).argmax(-1).numpy()
            record=dict(seed=seed,arm=arm,dev=float(per_pair(gold,pred).mean()),external_correct=int((ext[known]==ga[known]).sum()))
            summary['runs'].append(record);print(record,flush=True)
            if seed==42:
                predictions[arm]=pred
                if arm=='hard':save_file(model.state_dict(),'hard-seed42.safetensors')
    boot=np.random.default_rng(971).integers(0,len(dev),(1000,len(dev)))
    for k in ['random','parent']:
        delta=[(per_pair(gold[j],predictions['hard'][j])-per_pair(gold[j],predictions[k][j])).mean() for j in boot]
        summary['interval_vs_'+k]=np.percentile(delta,[2.5,97.5]).tolist()
    with open('pairs.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['aspect','sentiment','support',*[k+'_'+v for k in predictions for v in ('precision','recall','f1')]])
        for a,aspect in enumerate(release['aspects']):
            for label in (1,2,3):
                gt=gold[:,a]==label;scores=[]
                for pred in predictions.values():
                    p=pred[:,a]==label;tp=(p&gt).sum();scores.extend([tp/max(1,p.sum()),tp/max(1,gt.sum()),2*tp/max(1,p.sum()+gt.sum())])
                w.writerow([aspect,release['labels'][label],gt.sum(),*scores])
    Path('results.json').write_text(json.dumps(summary,indent=2));np.save('dev-seed42.npy',predictions['hard'])
if __name__=='__main__':main()
