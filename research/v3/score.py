"""Score a full replay and retain compact, row-level evidence."""
from fit import *
from collections import Counter
import re
aspects=json.loads((assets/'release.json').read_text())['aspects']
seen=set(map(norm,read('Train')))
def summarize(y,p):
 a=(y>0)&(p>0);b=(y==p)&a
 return dict(zip(['exact','macro','micro'],metric(y,p)),correct=int(b.sum()),wrong=int(a.sum()-b.sum()),miss=int(((y>0)&(p==0)).sum()),extra=int(((y==0)&(p>0)).sum()),whole=int((p==y).all(1).sum()),detect=float(200*a.sum()/((y>0).sum()+(p>0).sum())))
def bootstrap(y,p,q):
 def counts(pred):
  a=y[:,:,None]==np.arange(1,4);b=pred[:,:,None]==np.arange(1,4)
  return np.c_[(pred==y).all(1),(a&b).reshape(len(y),30),a.reshape(len(y),30).astype(int)+b.reshape(len(y),30)]
 def m(t):return np.array([100*t[0]/len(y),np.mean(200*t[1:31]/np.maximum(1,t[31:]))])
 u,v=counts(p),counts(q);rng=np.random.default_rng(42);diff=[]
 for _ in range(2000):
  i=rng.integers(0,len(y),len(y));diff.append(m(v[i].sum(0))-m(u[i].sum(0)))
 return np.percentile(diff,[2.5,97.5],axis=0).T.tolist()
for split in sys.argv[2:] or ['Dev','Test']:
 rows,texts,y,prob=load(Path(sys.argv[1])/(split+'.jsonl'),split)
 old,new=[np.array([[labels.index(z) for z in r[k]] for r in rows]) for k in ('base','pred')]
 assert np.array_equal(new,prob.argmax(2))
 with open('dataset-v1/original/'+split+'.csv',encoding='utf-8-sig') as f:
  for j,r in enumerate(csv.DictReader(f)):
   gold=dict(re.findall(r'\{([^#]+)#([^}]+)\}',r['label']))
   assert [gold.get(a,'NONE') for a in aspects]==rows[j]['gold']
 keep=np.array([norm(t) not in seen for t in texts])
 before=(old==y).all(1);after=(new==y).all(1)
 d=dict(n=len(y),routes=Counter(r['route'] for r in rows),baseline=summarize(y,old),fusion=summarize(y,new),overlap=np.where(~keep)[0].tolist(),clean_base=metric(y[keep],old[keep]),clean_fusion=metric(y[keep],new[keep]),gained=int((~before&after).sum()),lost=int((before&~after).sum()))
 if split=='Test':d['ci_exact_macro']=bootstrap(y,old,new)
 print(split,d)
 (root/(split+'.json')).write_text(json.dumps(d,indent=2)+'\n')
 with open(root/(split+'-pairs.csv'),'w') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['aspect','polarity','support','tp','fp','fn','v22_f1','fusion_f1'])
  for i,a in enumerate(aspects):
   for c,l in enumerate(labels[1:],1):
    g=y[:,i]==c
    def pair(p):
     b=p[:,i]==c;tp=int((g&b).sum());return tp,int(b.sum()-tp),int(g.sum()-tp),200*tp/max(1,int(g.sum()+b.sum()))
    tp,fp,fn,s=pair(new);w.writerow([a,l,g.sum(),tp,fp,fn,pair(old)[3],s])
 with open(root/(split+'-rows.csv'),'w') as f:
  w=csv.writer(f,lineterminator='\n');w.writerow(['index','gold','v22','fusion','route','truncated','overlap'])
  for i,r in enumerate(rows):w.writerow([i,*[''.join(map(str,z[i])) for z in (y,old,new)],r['route'],int(r['truncated']),int(not keep[i])])
