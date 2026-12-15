"""Fit the second stage on Dev only. Run from repository root."""
import numpy as np, csv,json,sys,subprocess,unicodedata,hashlib
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax
from pathlib import Path
root=Path('research/v3')
assets=Path('local-web/assets/bami')
labels=['NONE','Negative','Neutral','Positive']
def read(split):
 with open('dataset-v1/original/'+split+'.csv',encoding='utf-8-sig') as f:return [x['comment'] for x in csv.DictReader(f)]
def norm(s):return ' '.join(unicodedata.normalize('NFC',s).lower().split())
def load(path,split):
 rows=sorted(map(json.loads,open(path)),key=lambda r:r['i'])
 texts=read(split)
 assert [r['i'] for r in rows]==list(range(len(texts)))
 y=np.array([[labels.index(z) for z in r['gold']] for r in rows])
 p=np.array([r['p'] or np.eye(4)[[labels.index(z) for z in r['pred']]] for r in rows])
 return rows,texts,y,p
def metric(y,p):
 hit=(p==y)&(y!=0)
 m=(y[:,:,None]==np.arange(1,4)); n=(p[:,:,None]==np.arange(1,4))
 return [float(np.all(y==p,1).mean()*100),float((200*(m&n).sum(0)/np.maximum(1,m.sum(0)+n.sum(0))).mean()),float(200*hit.sum()/((p!=0).sum()+(y!=0).sum()))]
def features(p,lex,mode):
 # One common slope per source, four intercepts and optional aspect-specific intercepts.
 n=len(p)
 a=[np.log(np.maximum(p,1e-12))]
 if mode!='solo':a.append(np.log(np.maximum(lex,1e-12)))
 a.extend(np.broadcast_to(e,p.shape) for e in np.eye(4))
 if mode=='local':
  a.extend(np.broadcast_to(e.reshape(10,4),p.shape) for e in np.eye(40))
 return np.stack(a,-1)
def train(x,y):
 one=np.eye(4)[y];reg=np.full(x.shape[-1],2.);reg[6:]=20
 def fn(w):
  s=x@w
  return -(log_softmax(s,axis=-1)*one).sum()+.5*(reg*w*w).sum(),np.einsum('ijk,ijkl->l',softmax(s,axis=-1)-one,x)+reg*w
 opt=minimize(fn,np.zeros(len(reg)),jac=True,method='L-BFGS-B',options={'ftol':1e-12})
 assert opt.success,opt.message
 return opt.x
if __name__=='__main__':
 rows,texts,y,p=load(sys.argv[1],'Dev')
 lex=np.array(list(map(json.loads,subprocess.check_output(['node',str(root/'lex.cjs')],input=json.dumps(texts).encode()).splitlines())))
 seen=set(map(norm,read('Train')))
 ok=np.array([r['route']=='specialist' and norm(t) not in seen for r,t in zip(rows,texts)])
 folds=np.array([int(hashlib.sha256(norm(t).encode()).hexdigest(),16)%5 for t in texts])
 choices=[];models={}
 def record(method,bias,s,neutral=0):
  z=s.copy();z[:,:,0]+=bias;z[:,:,2]+=neutral
  pred=z.argmax(2);pred[~ok]=p[~ok].argmax(2)
  choices.append([method,bias,*metric(y[ok],pred[ok]),neutral])
 record('base',0,np.log(np.maximum(p,1e-12)))
 for mode in ['solo','fusion','local']:
  x=features(p,lex,mode);oof=np.zeros_like(p)
  for f in range(5):
   mask=ok&(folds!=f)
   oof[folds==f]=x[folds==f]@train(x[mask],y[mask])
  models[mode]=train(x[ok],y[ok]).tolist()
  for bias in [-.6,-.4,-.2,0,.2,.4]:
   for neutral in [0,.4,.8,1.2,1.6]:record(mode,bias,oof,neutral)
 # After exploring Dev, favor macro among compact candidates gaining >=2 exact points.
 eligible=[r for r in choices if r[0] in ("solo","fusion") and r[2]>=choices[0][2]+2 and r[3]>=choices[0][3]]
 win=max(eligible,key=lambda r:(r[3],r[2])) if eligible else choices[0]
 with open(root/'selection.csv','w') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['model','none_shift','exact','macro','micro','neutral_shift']);w.writerows(choices)
 print(ok.sum(),win)
 mode,shift=win[:2]
 spec=dict(mode=mode,neutral=win[5],shift=shift,weights=models.get(mode,[]),n=int(ok.sum()),lex_sha256=hashlib.sha256((assets.parent/'weights.json').read_bytes()).hexdigest())
 (assets/'fusion.json').write_text(json.dumps(spec,indent=2)+'\n')
