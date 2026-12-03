"""Fit a task head with a frozen int8 BamiBERT encoder. Train/Dev only."""
import csv, json, re, sys, unicodedata
from pathlib import Path
import numpy as np
import torch
from torch import nn
from tokenizers import Tokenizer
import onnxruntime as ort

ASPECTS = ['BATTERY','CAMERA','DESIGN','FEATURES','GENERAL','PERFORMANCE','PRICE','SCREEN','SER&ACC','STORAGE']
LABELS = ['NONE','Negative','Neutral','Positive']
MAX_LEN = 128
def normalize(s):
    return ' '.join(unicodedata.normalize('NFC',s).split())
def encode_split(name, directory, tok, session):
    with (directory/(name+'.csv')).open(encoding='utf-8-sig') as f:
        rows=list(csv.DictReader(f))
    ids=[encoding.ids for encoding in tok.encode_batch([normalize(r['comment']) for r in rows])]
    yy=np.zeros((len(rows),10),np.int64)
    for i,r in enumerate(rows):
        for a,s in re.findall(r'\{([^{}#]+)#([^{}#]+)\}',r['label']):
            yy[i,ASPECTS.index(a)]=LABELS.index(s)
    file=Path(name+'-features.npy')
    features=np.lib.format.open_memmap(file,mode='w+',dtype='float16',shape=(len(rows),MAX_LEN,768))
    lengths=np.array([len(a) for a in ids])
    order=np.argsort(lengths)
    chunk_size=12 if name=='Train' else 1
    for offset in range(0,len(rows),chunk_size):
        chunk=order[offset:offset+chunk_size]
        padded=np.full((len(chunk),max(lengths[chunk])),1,dtype=np.int64)
        for j,i in enumerate(chunk):
            padded[j,:lengths[i]]=ids[i]
        out=session.run(None,{'ids':padded})[0]
        for j,i in enumerate(chunk):
            features[i,:lengths[i]]=out[j,:lengths[i]]
        if offset%600==0: print(name,offset,'/',len(rows),flush=True)
    return features,lengths,torch.tensor(yy)
class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection=nn.Sequential(nn.Linear(768,192),nn.GELU(),nn.Dropout(.15))
        self.attention=nn.Linear(192,10)
        self.classifier=nn.Parameter(torch.empty(10,192,4))
        nn.init.xavier_uniform_(self.classifier)
        self.bias=nn.Parameter(torch.zeros(10,4))
    def forward(self,hidden,mask):
        h=self.projection(hidden)
        att=self.attention(h).masked_fill(~mask.unsqueeze(-1),-10000.).softmax(1)
        pooled=att.transpose(1,2)@h
        return (pooled.unsqueeze(-1)*self.classifier).sum(2)+self.bias
def batch(split,indices):
    feat,length,y=split
    lens=length[indices]; width=max(lens)
    return torch.from_numpy(feat[indices,:width].astype('float32')),torch.arange(width)[None,:]<torch.tensor(lens)[:,None],y[indices]
def score(y,p):
    f=[]
    for j in range(10):
        for c in range(1,4):
            gold=y[:,j]==c; pred=p[:,j]==c
            f.append(2*(gold&pred).sum()/max(1,gold.sum()+pred.sum()))
    return float(np.mean(f))
if __name__=='__main__':
    torch.manual_seed(42); rng=np.random.default_rng(42); torch.set_num_threads(4)
    tok=Tokenizer.from_file('backbone/tokenizer.json');tok.enable_truncation(MAX_LEN)
    config=ort.SessionOptions(); config.intra_op_num_threads=6; config.inter_op_num_threads=1
    sess=ort.InferenceSession('encoder.onnx',config,providers=['CPUExecutionProvider'])
    tr,dv=[encode_split(s,Path(sys.argv[1]),tok,sess) for s in ['Train','Dev']]
    model=Head(); opt=torch.optim.AdamW(model.parameters(),lr=.001)
    counts=torch.stack([torch.bincount(tr[2][:,j],minlength=4) for j in range(10)]).clamp_min(1)
    weights=(counts.sum(1,keepdim=True)/counts).pow(.48)
    best=-1; stale=0
    for epoch in range(35):
        model.train()
        for idx in np.array_split(rng.permutation(len(tr[1])),122):
            h,mask,y=batch(tr,idx); logits=model(h,mask)
            loss=nn.functional.cross_entropy(logits.transpose(1,2),y,reduction='none')
            w=weights[torch.arange(10),y];loss=(loss*w).sum()/w.sum()
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model(*batch(dv,idx)[:2]).argmax(-1) for idx in np.array_split(np.arange(len(dv[1])),20)]).numpy()
        metric=score(dv[2].numpy(),pred); print('epoch',epoch+1,'dev',metric,flush=True)
        if metric>best:
            best=metric;stale=0
            torch.onnx.export(model,(h[:1],mask[:1]),'head.onnx',input_names=['hidden','mask'],output_names=['logits'],
                dynamic_axes={'hidden':{0:'batch',1:'length'},'mask':{0:'batch',1:'length'},'logits':{0:'batch'}},opset_version=17)
            Path('web-metrics.json').write_text(json.dumps({'joint_macro_f1_30':best,'epoch':epoch+1,'train':len(tr[1]),'dev':len(dv[1])}))
        else:
            stale+=1
            if stale>=5:break
