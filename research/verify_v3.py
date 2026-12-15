"""Verify published scores using only Python's standard library."""
import csv, json, math, re, hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
assets=root/'local-web/assets/bami'
def read(p):
 with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def check(x):
 if not x:raise ValueError('Evidence mismatch')
def sha(b):return hashlib.sha256(b).hexdigest()
spec=json.loads((assets/'fusion.json').read_text())
check(sha((assets.parent/'weights.json').read_bytes())==spec['lex_sha256'])
version,worker=(assets/'fusion-worker.mjs').read_bytes().split(b'\n',1)
check(sha(worker).encode() in version)
aspects=json.loads((assets/'release.json').read_text())['aspects']
label=['NONE','Negative','Neutral','Positive']
for split in ['Dev','Test']:
 d=root/'research/v3'
 rows=read(d/(split+'-rows.csv'));pairs=read(d/(split+'-pairs.csv'))
 original=read(root/('dataset-v1/original/'+split+'.csv'))
 s=json.loads((d/(split+'.json')).read_text())
 check(len(original)==len(rows)==s['n'] and len(pairs)==30)
 for i,(r,t) in enumerate(zip(rows,original)):
  g=dict(re.findall(r'\{([^#]+)#([^}]+)\}',t['label']))
  check(int(r['index'])==i and r['gold']==''.join(str(label.index(g.get(a,'NONE'))) for a in aspects))
  for key in ['v22','fusion']:check(re.fullmatch('[0123]{10}',r[key]))
 for key,name in [('v22','baseline'),('fusion','fusion')]:
  whole=sum(r[key]==r['gold'] for r in rows)
  check(whole==s[name]['whole'])
  scores=[]
  for i,pair in enumerate(pairs):
   a,c=divmod(i,3);l=str(c+1)
   check(pair['aspect']==aspects[a] and pair['polarity']==label[c+1])
   tp=sum(r['gold'][a]==r[key][a]==l for r in rows)
   fp=sum(r[key][a]==l for r in rows)-tp
   fn=sum(r['gold'][a]==l for r in rows)-tp
   if key=='fusion':check((tp,fp,fn)==tuple(int(pair[z]) for z in ['tp','fp','fn']))
   scores.append(200*tp/(2*tp+fp+fn or 1))
   check(math.isclose(float(pair[key+'_f1']),scores[-1]))
  check(math.isclose(sum(scores)/30,s[name]['macro']))
  print(split,key,whole,len(rows),'exact %.4f macro %.4f'%(100*whole/len(rows),sum(scores)/30))
 for key,a,b in [('gained','fusion','v22'),('lost','v22','fusion')]:
  check(sum(r[a]==r['gold']!=r[b] for r in rows)==s[key])
print('Verified both splits and all paired counts.')
