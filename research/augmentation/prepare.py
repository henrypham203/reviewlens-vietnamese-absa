"""Construct Train-only replay and synthetic examples. Keep source provenance."""
import csv, hashlib, json, random, re, unicodedata
from pathlib import Path
from collections import Counter
import argparse

def norm(s):
    return ' '.join(re.findall(r'\w+',unicodedata.normalize('NFC',s).lower()))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('data',type=Path); parser.add_argument('release',type=Path)
    args=parser.parse_args(); rng=random.Random(42)
    meta=json.loads(args.release.read_text()); aspects=meta['aspects']; labels=meta['labels']
    def original(split):
        rows=[]
        with (args.data/(split+'.csv')).open(encoding='utf-8-sig') as f:
            for i,r in enumerate(csv.DictReader(f)):
                y=[0]*10
                for a,s in re.findall(r'\{([^{}#]+)#([^{}#]+)\}',r['label']): y[aspects.index(a)]=labels.index(s)
                rows.append(dict(id=f'{split}:{i:05}',text=r['comment'],gold=y,split=split))
        return rows
    train=original('Train');dev=original('Dev')
    # Use text hashes only for held-out duplicate exclusion.
    with (args.data/'Test.csv').open(encoding='utf-8-sig') as f:
        held={norm(r['comment']) for r in csv.DictReader(f)}
    held.update(norm(r['text']) for r in dev)
    seen=held|{norm(r['text']) for r in train}
    replay=[];unique=set(held);rng.shuffle(train)
    for r in train:
        k=norm(r['text'])
        if k not in unique: replay.append(r);unique.add(k)
        if len(replay)==1152: break
    atoms=[]
    with Path(__file__).with_name('clauses.tsv').open() as f:
        for i,row in enumerate(csv.reader(f,delimiter='\t')):
            a,s,*texts=row
            for j,t in enumerate(texts): atoms.append((f'clause-{i+1}-{j+1}',aspects.index(a),labels.index(s),t))
    new=[];used=Counter()
    def add(parts):
        t=' '.join(x[3] for x in parts)
        if norm(t) in seen:return
        seen.add(norm(t)); y=[0]*10
        for _,a,s,_ in parts:y[a]=s
        new.append(dict(id=f'synthetic:{len(new):04}',text=t,gold=y,split='synthetic',sources=[x[0] for x in parts]))
        used.update(x[0] for x in parts)
    for atom in atoms:add([atom])
    pairs=[(a,b) for a in atoms for b in atoms if a[1]!=b[1]]
    rng.shuffle(pairs)
    for a,b in pairs:
        if len(new)>=224:break
        if used[a[0]]<7 and used[b[0]]<7:add([a,b])
    wr=csv.DictWriter(open('synthetic.csv','w',encoding='utf8',newline=''),fieldnames=['id','text','labels','source_clauses'])
    wr.writeheader()
    for r in new:wr.writerow(dict(id=r['id'],text=r['text'],labels=';'.join(aspects[i]+'#'+labels[k] for i,k in enumerate(r['gold']) if k),source_clauses=';'.join(r['sources'])))
    Path('rows.json').write_text(json.dumps(replay+new+dev,ensure_ascii=False))
    print('Replay/synthetic/Dev:',len(replay),len(new),len(dev))
if __name__=='__main__':main()
