import json,sys
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
from safetensors.torch import load_file,save_file
sys.path[:0]=['../hard-negative','../augmentation']
from mine import make_batch,weights,probs,Head
from experiment import per_pair
def main():
 torch.set_num_threads(4);rows=json.load(open('rows.json'));orig=torch.tensor([r['gold'] for r in rows]);new=torch.tensor([r['new'] for r in rows]);train,dev=[np.array([i for i,r in enumerate(rows) if r['split']==s]) for s in ('Train','Dev')]
 h=[torch.from_numpy(np.fromfile(f'cache/{i}.f32',np.float32).reshape(-1,768)) for i in range(len(rows))]
 state={k[5:]:v for k,v in load_file('../run/selected.safetensors').items() if k.startswith('head.')}
 teacher=Head();teacher.load_state_dict(state);parent=probs(teacher,h,dev).argmax(-1).numpy()
 assert np.array_equal(parent,[r['pred'] for r in json.load(open('../run/dev-web.json'))['reviews']])
 def evaluate(p):return {name:float(per_pair(y[dev].numpy(),p).mean()) for name,y in [('official_dev',orig),('refined_dev',new)]}
 out=dict(parent=evaluate(parent),n_train=len(train),n_changed_train=int((orig[train]!=new[train]).any(1).sum()),n_dev=len(dev),runs=[])
 w=weights(orig[train])
 for seed in [42,73,101]:
  for name,y in [('original',orig),('refined',new)]:
   torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Head();model.load_state_dict(state);opt=torch.optim.AdamW(model.parameters(),lr=.000035,weight_decay=.01)
   for _ in range(2):
    order=rng.permutation(train);model.train()
    for offset in range(0,len(order),32):
     ix=order[offset:offset+32];xb=make_batch(h,ix);z=model(*xb);yy=y[ix]
     ce=(F.cross_entropy(z.transpose(1,2),yy,reduction='none')*w[torch.arange(10),yy]).mean()
     with torch.no_grad():p=teacher(*xb).softmax(-1)
     loss=ce+.5*F.kl_div(z.log_softmax(-1),p,reduction='none').sum(-1).mean()
     opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
   pred=probs(model,h,dev).argmax(-1).numpy()
   out['runs'].append(dict(seed=seed,training_labels=name,**evaluate(pred)))
   if seed==42 and name=='refined':save_file(model.state_dict(),'refined-head-seed42.safetensors')
 Path('trial.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
