"""Map explicit source term polarities, retaining an unknown mask for other aspects."""
import csv,json,re,unicodedata,hashlib,sys
from pathlib import Path
from collections import defaultdict,Counter
from prepare import norm
def key(s):return norm(s.replace('_',' '))
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
mapping={
 'BATTERY':['pin','bin','thời lượng pin','tụt pin','sạc nhanh'],
 'CAMERA':['camera','cam','camera trước','camera sau','chụp hình','chụp ảnh','quay phim'],
 'DESIGN':['thiết kế','kiểu dáng','ngoại hình'],
 'FEATURES':['âm thanh','loa','wifi','kết nối','sóng','loa ngoài','bluetooth'],
 'PERFORMANCE':['cấu hình','hiệu năng','chip','ram','tốc độ xử lý'],
 'PRICE':['giá','giá bán','giá tiền'],
 'SCREEN':['màn hình','màn','độ sáng'],
 'SER&ACC':['nhân viên','nhân viên tư vấn','bảo hành','giao hàng','nhân viên bán hàng'],
 'STORAGE':['bộ nhớ trong','dung lượng lưu trữ']}
def shingles(s):
 w=s.split()
 return set(' '.join(w[i:i+4]) for i in range(len(w)-3))
def main():
 data=Path(sys.argv[1]);release=json.loads(Path(sys.argv[2]).read_text())
 lookup={key(t):release['aspects'].index(a) for a,terms in mapping.items() for t in terms}
 products=defaultdict(set);original={}
 def read(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
 for r in read('external/tgdd_phone_reviews_raw.csv'):
  k=key(r['content']);products[k].add(r['product_name']);original[k]=r['content']
 aspect_votes=defaultdict(lambda:defaultdict(set))
 for r in read('external/Dataset_ASC_final.csv'):
  k=key(r['sentence_segmented']);t=key(r['term_segmented'])
  if k in products and t in lookup and r['polarity'].capitalize() in release['labels'][1:]:
   aspect_votes[k][lookup[t]].add(release['labels'].index(r['polarity'].capitalize()))
 # Block near duplicates across all three benchmark splits and between external rows.
 occupied=set();index=defaultdict(set);sig=[]
 def register(k):
  occupied.add(k);sh=shingles(k)
  for v in sh:index[v].add(len(sig))
  sig.append(sh)
 for split in ['Train','Dev','Test']:
  for r in read(data/(split+'.csv')):register(key(r['comment']))
 def duplicate(k):
  if k in occupied:return True
  sh=shingles(k);hits=Counter(j for v in sh for j in index[v])
  return any(n/(len(sh)+len(sig[j])-n)>=.65 for j,n in hits.items())
 rows=json.loads(Path('rows.json').read_text());rows=[r for r in rows if not r['split'].startswith('external')]
 audit=[]
 for k in sorted(aspect_votes,key=sha):
  if len(k.split())<6 or len(products[k])!=1 or duplicate(k):continue
  y=[-1]*10
  for a,v in aspect_votes[k].items():
   if len(v)==1:y[a]=next(iter(v))
  if max(y)<1:continue
  product=next(iter(products[k]));bucket=int(sha('RL-group:'+key(product))[:8],16)%5
  split='external_audit' if bucket==0 else 'external_train'
  r=dict(id='external:'+sha(k)[:16],text=original[k],split=split,gold=y)
  rows.append(r);register(k);audit.append([r['id'],sha(key(product)),split,sum(v>=0 for v in y)])
 Path('rows.json').write_text(json.dumps(rows,ensure_ascii=False))
 with open('external-provenance.csv','w',newline='') as f:
  w=csv.writer(f);w.writerow(['review_hash_id','product_hash','split','mapped_aspects']);w.writerows(audit)
 print(Counter(r[2] for r in audit),flush=True)
if __name__=='__main__':main()
