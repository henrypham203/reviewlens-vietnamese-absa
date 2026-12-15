"""Run beside Dev.jsonl, Test.jsonl and their corresponding -overrides.json files."""
import json
from pathlib import Path
import numpy as np
from collections import Counter
for split in ('Dev','Test'):
 rows=[json.loads(l) for l in Path(split+'.jsonl').read_text().splitlines()]
 labels=['NONE','Negative','Neutral','Positive']
 arr=lambda x:np.array([[labels.index(y) for y in r] for r in x])
 gold=arr([r['gold'] for r in rows]);new=arr([r['pred'] for r in rows]);old=new.copy()
 for r in json.loads(Path(split+'-overrides.json').read_text()):
  ix=r['i'];assert np.array_equal(new[ix],arr([r['new']])[0]);old[ix]=arr([r['old']])[0]
 def counts(y):
  g=gold[:,:,None]==np.arange(1,4);p=y[:,:,None]==np.arange(1,4)
  return np.concatenate([(g&p).reshape(len(y),30),(g.astype(int)+p).reshape(len(y),30)],axis=1)
 def macro(k):
  tp,den=np.split(k,2,axis=-1)
  return np.divide(200*tp,den,out=np.zeros_like(tp,dtype=float),where=den>0).mean(axis=-1)
 a,b=counts(old),counts(new); good=np.all(old==gold,axis=1);ok=np.all(new==gold,axis=1)
 rng=np.random.default_rng(42);diffs=[]
 for _ in range(2000):
  idx=rng.integers(0,len(rows),len(rows));diffs.append(macro(b[idx].sum(0))-macro(a[idx].sum(0)))
 print(split,Counter(r['route'] for r in rows),int((~good&ok).sum()),int((good&~ok).sum()),int((good&ok).sum()),int((~good&~ok).sum()),macro(a.sum(0)),macro(b.sum(0)),np.percentile(diffs,[2.5,97.5]))
