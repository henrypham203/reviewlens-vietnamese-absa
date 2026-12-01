import json, math, re, html, unicodedata
from pathlib import Path
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
class BamiABSA(nn.Module):
    def __init__(self,config,mode='flat'):
        super().__init__(); self.mode=mode
        self.encoder=AutoModel.from_config(config,add_pooling_layer=False)
        h=config.hidden_size
        self.dropout=nn.Dropout(0.1)
        if mode=='flat':
            self.head=nn.Linear(h,40)
        elif mode=='attention':
            self.queries=nn.Parameter(torch.empty(10,h))
            nn.init.normal_(self.queries,std=0.02)
            self.keys=nn.Linear(h,h)
            self.fusion=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.LayerNorm(h),nn.Dropout(0.1))
            self.heads=nn.ModuleList([nn.Linear(h,4) for _ in range(10)])
        else: raise ValueError(mode)
    def forward(self,**batch):
        tokens=self.encoder(**batch).last_hidden_state
        if self.mode=='flat': return self.head(self.dropout(tokens[:,0])).reshape(-1,10,4)
        # Attention riêng từng aspect; mask padding để không học từ token đệm.
        att=torch.einsum('bth,ah->bat',torch.tanh(self.keys(tokens)),self.queries)
        att=att.float()/math.sqrt(tokens.shape[-1])
        att=att.masked_fill(~batch['attention_mask'][:,None,:].bool(),-1e4).softmax(-1)
        local=torch.einsum('bat,bth->bah',att.to(tokens.dtype),tokens)
        global_cls=tokens[:,0,None,:].expand(-1,10,-1)
        feature=self.fusion(torch.cat([local,global_cls],-1))
        return torch.stack([head(feature[:,j]) for j,head in enumerate(self.heads)],1)

class Predictor:
    def __init__(self,folder,device=None):
        root=Path(folder); self.device=torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        meta=json.loads((root/'protocol.json').read_text())
        import hashlib
        frozen=json.loads((root/'frozen_manifest.json').read_text())
        assert hashlib.sha256((root/'selected.pt').read_bytes()).hexdigest()==frozen['model_sha256']
        self.aspects=meta['aspects'];self.labels=meta['labels'];self.max_length=meta['max_length']
        self.tokenizer=AutoTokenizer.from_pretrained(root/'tokenizer',local_files_only=True,use_fast=True)
        config=AutoConfig.from_pretrained(root/'encoder_config',local_files_only=True)
        state=torch.load(root/'selected.pt',map_location='cpu',weights_only=True)
        self.model=BamiABSA(config,mode='attention' if 'queries' in state else 'flat')
        self.model.load_state_dict(state);self.model.to(self.device).eval()
    @torch.no_grad()
    def predict(self,text):
        text=unicodedata.normalize('NFC',html.unescape(text))
        text=text.replace('\\n',' ').replace('\\r',' ').replace('\\t',' ')
        text=re.sub(r'\s+',' ',text).strip()
        if not text:raise ValueError('Review trống')
        count=len(self.tokenizer(text,truncation=False)['input_ids'])
        b=self.tokenizer(text,truncation=True,max_length=self.max_length,return_tensors='pt')
        p=self.model(**{k:v.to(self.device) for k,v in b.items()}).float().softmax(-1)[0].cpu()
        return {'aspects':self.aspects,'labels':[self.labels[i] for i in p.argmax(-1).tolist()],
                'probabilities':p.tolist(),'token_count':count,'truncated':count>self.max_length}
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--folder',default='.');p.add_argument('--text',required=True);p.add_argument('--device',default=None)
    args=p.parse_args();print(json.dumps(Predictor(args.folder,args.device).predict(args.text),ensure_ascii=False,indent=2))
