import json,math,sys,time
from pathlib import Path
import numpy as np,torch
from torch import nn
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
sys.path.insert(0,str(Path('../site/training').resolve()))
from export_encoder import Encoder
from train_head import batch,score
class Head(nn.Module):
 def __init__(self):
    super().__init__();self.keys=nn.Sequential(nn.Linear(768,160),nn.Tanh(),nn.Linear(160,10))
    self.h=nn.Sequential(nn.Linear(1536,320),nn.GELU(),nn.LayerNorm(320),nn.Dropout(.15))
    self.w=nn.Parameter(torch.empty(10,320,4));nn.init.xavier_uniform_(self.w);self.bias=nn.Parameter(torch.zeros(10,4))
 def forward(self,hidden,mask):
    att=self.keys(hidden).masked_fill(~mask.unsqueeze(-1),-1e4).softmax(1)
    features=self.h(torch.cat((att.transpose(1,2)@hidden,hidden[:,:1].expand(-1,10,-1)),-1))
    return (features.unsqueeze(-1)*self.w).sum(2)+self.bias
class Model(nn.Module):
 def __init__(self):
    super().__init__();self.blocks=Encoder(load_file('../base/model.safetensors')).layers[8:];self.head=Head()
 def forward(self,x,mask):
    b,t,_=x.shape
    for m in self.blocks:
        q,k,v=[m[n](x).reshape(b,t,12,64).transpose(1,2) for n in ('q','k','v')]
        a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask[:,None,None,:])
        x=m['norm1'](x+F.dropout(m['out'](a.transpose(1,2).reshape(b,t,768)),.08,self.training))
        x=m['norm2'](x+F.dropout(m['down'](F.gelu(m['up'](x))),.08,self.training))
    return self.head(x,mask)
def groups(l,rng,shuffle):
    order=rng.permutation(len(l)) if shuffle else np.arange(len(l));pieces=[]
    for i in range(0,len(l),512):
        chunk=order[i:i+512];chunk=chunk[np.argsort(l[chunk])]
        pieces.extend(chunk[j:j+32] for j in range(0,len(chunk),32))
    if shuffle:rng.shuffle(pieces)
    return pieces
def main():
 torch.set_num_threads(8);torch.manual_seed(42);rng=np.random.default_rng(42)
 def read(k):
    d=np.load(k+'.npz');return np.load(k+'-features.npy',mmap_mode='r'),d['l'],torch.tensor(d['y'])
 tr,dv=read('Train'),read('Dev');model=Model();model.blocks.requires_grad_(False);count=torch.stack([torch.bincount(tr[2][:,i],minlength=4) for i in range(10)])
 w=(len(tr[1])/(4*count.clamp_min(1))).sqrt().clamp_max(5);w=w*len(tr[1])/(w*count).sum(1,keepdim=True)
 opt=torch.optim.AdamW([{'params':model.blocks.parameters(),'lr':3e-5},{'params':model.head.parameters(),'lr':3e-4}],weight_decay=.01,fused=True)
 steps=7*math.ceil(len(tr[1])/32);warm=int(.08*steps)
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda t:min((t+1)/warm,max(.05,(steps-t)/(steps-warm))))
 best=-1;stale=0;history=[]
 for e in range(1,8):
    start=time.monotonic();model.train()
    for j,idx in enumerate(groups(tr[1],rng,True)):
        opt.zero_grad(set_to_none=True);micro=max(4,min(32,900//max(tr[1][idx])))
        for n in range(0,len(idx),micro):
            part=idx[n:n+micro];h,mask,y=batch(tr,part)
            with torch.autocast('cpu',torch.bfloat16):z=model(h,mask)
            loss=(F.cross_entropy(z.float().transpose(1,2),y,reduction='none')*w[torch.arange(10),y]).mean()
            (loss*len(part)/len(idx)).backward()
        nn.utils.clip_grad_norm_(model.parameters(),1);opt.step();sched.step()
        if j%100==0:print(e,j,round(time.monotonic()-start),flush=True)
    model.eval();pred=np.zeros_like(dv[2].numpy())
    with torch.no_grad(),torch.autocast('cpu',torch.bfloat16):
        for idx in groups(dv[1],rng,False):
            h,mask,y=batch(dv,idx);pred[idx]=model(h,mask).argmax(-1).numpy()
    f=score(dv[2].numpy(),pred);history.append(dict(epoch=e,dev=f,seconds=round(time.monotonic()-start)))
    if f>best:
        best=f;stale=0;save_file(model.state_dict(),'selected.tmp');Path('selected.tmp').replace('selected.safetensors')
    else:stale+=1
    Path('history.json').write_text(json.dumps(history,indent=2));print(history[-1],flush=True)
    if stale>=2:break
 Path('complete').touch()
if __name__=='__main__':main()
