"""Mine out-of-fold predictions on 1,152 original UIT Train reviews."""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
sys.path[:0]=['../run','../augmentation']
from train import Model, batch
from experiment import Head
from prepare import norm

def make_batch(hidden, ids):
    subset=[hidden[i] for i in ids]
    lengths=torch.tensor([len(x) for x in subset])
    return nn.utils.rnn.pad_sequence(subset,batch_first=True), torch.arange(lengths.max())[None,:]<lengths[:,None]

def weights(y):
    counts=torch.stack([torch.bincount(y[:,a],minlength=4) for a in range(10)])
    w=(len(y)/(4*counts.clamp_min(1))).sqrt().clamp_max(5)
    return w*len(y)/(counts*w).sum(1,keepdim=True)

@torch.no_grad()
def probs(model,h,ids):
    model.eval()
    return torch.cat([model(*make_batch(h,ids[i:i+32])).softmax(-1) for i in range(0,len(ids),32)])

def main():
    torch.manual_seed(42);torch.set_num_threads(5)
    rows=[r for r in json.load(open('../augmentation/rows.json')) if r['split']=='Train']
    ids=np.array([int(r['id'].split(':')[1]) for r in rows])
    yy=torch.tensor([r['gold'] for r in rows])
    pack=np.load('../run/Train.npz')
    assert np.array_equal(yy.numpy(),pack['y'][ids])
    split=(np.load('../run/Train-features.npy',mmap_mode='r'),pack['l'],torch.tensor(pack['y']))
    backbone=Model().eval()
    # Capture final encoder states before the unused, randomly initialized head.
    h=[]
    def capture(module,args):h.extend(x[m].detach().clone() for x,m in zip(*args))
    hook=backbone.head.register_forward_pre_hook(capture)
    with torch.no_grad():
        for chunk in np.array_split(ids,72):
            x,mask,_=batch(split,chunk);backbone(x,mask)
    hook.remove();del backbone
    folds=np.array([int(hashlib.sha256(norm(r['text']).encode()).hexdigest()[:8],16)%3 for r in rows])
    predictions=torch.zeros(len(rows),10,4)
    for fold in range(3):
        train=np.flatnonzero(folds!=fold);held=np.flatnonzero(folds==fold)
        rng=np.random.default_rng(138+fold);torch.manual_seed(138+fold)
        net=Head();nn.init.xavier_uniform_(net.w);weight=weights(yy[train]);opt=torch.optim.AdamW(net.parameters(),lr=.00055)
        for epoch in range(8):
            net.train()
            for ix in np.array_split(rng.permutation(train),int(np.ceil(len(train)/32))):
                y=yy[ix];z=net(*make_batch(h,ix));loss=(F.cross_entropy(z.transpose(1,2),y,reduction='none')*weight[torch.arange(10),y]).mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1);opt.step()
        predictions[held]=probs(net,h,held)
    np.save('oof.npy',predictions.numpy());np.save('folds.npy',folds)
if __name__=='__main__':main()
