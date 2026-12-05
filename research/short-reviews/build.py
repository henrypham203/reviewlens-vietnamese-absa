"""Build a compositional short-review lexicon from synthetic labeled training clauses."""
import csv
import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
data = json.loads((HERE / 'patterns.json').read_text())
def norm(text):
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFC', text).lower()))
blocked = set()
for path in (ROOT/'dataset-v1/original').glob('*.csv'):
    with path.open(encoding='utf-8-sig') as f:
        blocked.update(norm(r['comment']) for r in csv.DictReader(f))
aspects = list(data)
examples = {}
def add(subject, phrase, aspect, polarity):
    key = norm(subject + ' ' + phrase)
    label = (subject, phrase, aspect, polarity)
    if key not in blocked:
        assert key not in examples or examples[key] == label
        examples[key] = label
for aspect, spec in data.items():
    for subject in spec['subjects'].split('|'):
        for polarity in ('Positive', 'Negative', 'Neutral'):
            for phrase in spec[polarity].split('|'):
                add(subject, phrase, aspect, polarity)
# When an unqualified phone is called beautiful/ugly, tag appearance.
for subject in data['GENERAL']['subjects'].split('|'):
    for polarity, phrases in [('Positive',['đẹp','sang','đẹp mắt']),('Negative',['xấu','xấu xí','không đẹp'])]:
        for phrase in phrases:
            add(subject, phrase, 'DESIGN', polarity)
    for polarity, phrases in [('Positive',['mượt','không lag']),('Negative',['lag','giật','đơ'])]:
        for phrase in phrases:
            add(subject, phrase, 'PERFORMANCE', polarity)
def save(name, rows):
    with (HERE/name).open('w',newline='',encoding='utf8') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(['comment','label'])
        writer.writerows(rows)
save('Train-short.csv',[(s+' '+p,'{'+a+'#'+y+'}') for s,p,a,y in examples.values()])
# Factor identical sets of predicate labels so the browser asset stays small.
groups = defaultdict(dict)
for s,p,a,y in examples.values():
    groups[s][p]=[aspects.index(a), ['NONE','Negative','Neutral','Positive'].index(y)]
tables = []
subjects = {}
for subject, table in groups.items():
    if table not in tables:
        tables.append(table)
    subjects[subject]=tables.index(table)
asset=ROOT/'local-web/assets/bami/short-lexicon.json'
asset.write_text(json.dumps({'subjects':subjects,'tables':tables},ensure_ascii=False,separators=(',',':'))+'\n')
# Stress split: unseen surface forms, sharing vocabulary with the training clauses.
# The separately authored challenge includes colloquialisms outside the grammar.
import hashlib
fmt = ['{} này {}', '{} {} thiệt', '{} {} thật', '{} {} quá']
dev = {}
reserved = set(blocked) | set(examples)
challenge = []
for line in (HERE/'challenge.txt').read_text().splitlines():
    tags, comment = line.split('|')
    lab = ''.join('{'+t[:-1]+'#'+{'+':'Positive','-':'Negative','0':'Neutral'}[t[-1]]+'}' for t in tags.split(',') if t!='NONE')
    challenge.append((comment,lab))
    reserved.add(norm(comment))
for s,p,a,y in examples.values():
    # "này" preserves neutral specifications; avoid intensity modifiers on them.
    pick = int.from_bytes(hashlib.sha256((s+p).encode()).digest()[:2],'big')
    text = (fmt[0] if y=='Neutral' else fmt[pick % len(fmt)]).format(s,p)
    if norm(text) not in reserved:
        dev[norm(text)] = (text,'{'+a+'#'+y+'}')
# Cross-aspect short clauses, deterministic and balanced across ordered aspect pairs.
import random
rng=random.Random(42)
by_aspect={a:[r for r in examples.values() if r[2]==a] for a in aspects}
for a in aspects:
    for b in aspects:
        if a==b: continue
        for _ in range(6):
            left,right=rng.choice(by_aspect[a]),rng.choice(by_aspect[b])
            text=' '.join(left[:2])+' nhưng '+' '.join(right[:2])
            if len(text.split())<=12 and norm(text) not in reserved:
                dev[norm(text)]=(text,'{'+a+'#'+left[3]+'};{'+b+'#'+right[3]+'}')
save('Dev-short.csv',list(dev.values()))
save('challenge.csv',challenge)

# Unseen sentence frames designed to exercise the learned/fallback paths.
spoken=[]
for aspect in aspects:
    for pol in ('Negative','Neutral','Positive'):
        population=[r for r in by_aspect[aspect] if r[3]==pol]
        for frame in ('Mình thấy {} {}','Cá nhân mình thấy {} {}','Công nhận {} {}'):
            subject,phrase,_,_=rng.choice(population)
            text=frame.format(subject,phrase)
            if norm(text) not in reserved and norm(text) not in dev:
                spoken.append((text,'{'+aspect+'#'+pol+'}'))
                reserved.add(norm(text))
save('Dev-paraphrase.csv',spoken)
