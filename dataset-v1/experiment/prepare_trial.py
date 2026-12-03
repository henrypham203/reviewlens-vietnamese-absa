import csv,json,re,unicodedata
from pathlib import Path
base=Path('v1');archive=json.load(open('../augmentation/rows.json'))
meta=json.load(open('../run/release.json')); rows=[];cache=Path('cache');cache.mkdir(exist_ok=True)
def norm(t):return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFC',t).lower()))
def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def gold(label):
 d=dict(re.findall(r'\{([^{}#]+)#([^{}#]+)\}',label))
 return [meta['labels'].index(d.get(a,'NONE')) for a in meta['aspects']]
def add(row,i=None):
 j=len(rows);rows.append(row)
 if i is not None and not (cache/f'{j}.f32').exists():(cache/f'{j}.f32').symlink_to((Path('../augmentation/cache')/f'{i}.f32').resolve())
original={s:read(base/'original'/(s+'.csv')) for s in ('Train','Dev','Test')}
revised={s:read(base/'refined'/(s+'.csv')) for s in ('Train','Dev')}
used={norm(r['comment']) for s in ['Dev','Test'] for r in original[s]}
for i,r in enumerate(archive):
 s=r['split']
 if s not in revised:continue
 j=int(r['id'].split(':')[1]);new=gold(revised[s][j]['label']);assert r['gold']==gold(original[s][j]['label'])
 add({**r,'new':new},i)
 if s=='Train':used.add(norm(r['text']))
for j,(o,r) in enumerate(zip(original['Train'],revised['Train'])):
 if r['label']!=o['label'] and norm(r['comment']) not in used:
  add(dict(id=f'Train:{j:05}',split='Train',text=r['comment'],gold=gold(o['label']),new=gold(r['label'])));used.add(norm(r['comment']))
Path('rows.json').write_text(json.dumps(rows,ensure_ascii=False))
