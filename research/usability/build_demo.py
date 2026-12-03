"""Rebuild a curated comparison sample; row numbers refer to original UIT files."""
from pathlib import Path
import csv,json,re
root=Path(__file__).resolve().parents[2]
source=root/'dataset-v1/original'
groups={'Galaxy A51':[('Train',i) for i in [257,1227,1364,1446,1608,1705,2250,2253,2766,2951,2968,3739,4534,5905,6052,7485]],'Galaxy A71':[('Train',i) for i in [1454,1861,2015,2132,2685,2729,2829,3009,4033,4697,4831,5047,5520,6673,7137,7275]]}
aspects=json.loads((root/'dist/assets/bami/release.json').read_text())['aspects']
with (source/'Train.csv').open(encoding='utf-8-sig') as f: train=list(csv.DictReader(f))
rows=[]
for product,refs in groups.items():
 for j,(split,i) in enumerate(refs):
  r=train[i]; pairs=dict(re.findall(r'\{([^{}#]+)#([^{}#]+)\}',r['label']))
  rows.append(dict(id=f'{split}:{i:05}',product=product,text=r['comment'],set='AB'[j%2],pred=[['NONE','Negative','Neutral','Positive'].index(pairs.get(a,'NONE')) for a in aspects]))
assets=root/'dist/assets'
(assets/'compare-demo.json').write_text(json.dumps(dict(aspects=aspects,reviews=rows),ensure_ascii=False))
for key in ['all','A','B']:
 with (assets/f'compare-{key}.csv').open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.writer(f);w.writerow(['review_id','product','review'])
  for r in sorted(rows,key=lambda r:r['id']):
   if key=='all' or r['set']==key:w.writerow([r['id'],r['product'],r['text']])
