"""Rebuild EDA, baseline metrics and the error audit from a ReviewLens web release."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from bilstm_fasttext import ASPECTS, LABELS, read_split, report


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot(train_rows, output):
    fig, ax = plt.subplots(figsize=(10,5.4), layout='constrained')
    start = np.zeros(10)
    for key, color in [('Positive','#347460'),('Neutral','#d5a543'),('Negative','#b45651')]:
        values = np.array([r[key] for r in train_rows])
        ax.barh(ASPECTS, values, left=start, color=color, label=key)
        start += values
    ax.invert_yaxis()
    ax.set_xlabel('Annotated aspect mentions in the training split')
    ax.set_title('UIT-ViSFD · Training label distribution',loc='left',fontweight='bold')
    ax.legend(frameon=False)
    ax.spines[['top','right']].set_visible(False)
    fig.savefig(output/'train-distribution.png',dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=Path('research/results'))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    release = json.loads((args.assets/'bami/release.json').read_text())
    dev = json.loads((args.assets/'dev-web.json').read_text())
    if dev['model_sha'] != release['model_sha256']:
        raise ValueError('Dev predictions do not match the web release')
    stats, distribution, scores, cpu_pairs = [], [], {}, []
    for split in ['Train','Dev','Test']:
        source = args.data/(split+'.csv')
        with source.open(encoding='utf-8-sig') as f:
            texts = [row['comment'] for row in csv.DictReader(f)]
        words, gold = read_split(args.data,split)
        gold = gold.numpy()
        length = [len(s) for s in words]
        stats.append(dict(split=split,reviews=len(words),decisions=gold.size,
            none=int((gold==0).sum()),mentions=int((gold!=0).sum()),median_tokens=float(np.median(length)),
            p95_tokens=float(np.percentile(length,95)),over_128=sum(n>128 for n in length),
            sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
        for j,a in enumerate(ASPECTS):
            distribution.append(dict(split=split,aspect=a,**{l:int((gold[:,j]==k).sum()) for k,l in enumerate(LABELS)}))
        if split=='Train':
            continue
        cmd=['node',str(Path(__file__).with_name('score_tfidf.cjs')),str(args.assets)]
        raw=subprocess.run(cmd,input=json.dumps(texts),text=True,capture_output=True,check=True)
        scores[split], pairs=report(gold,np.array(json.loads(raw.stdout)))
        cpu_pairs.extend(dict(split=split,**r) for r in pairs)
        if split=='Dev':
            assert texts==[r['text'] for r in dev['reviews']]
            assert np.array_equal(gold,np.array([r['gold'] for r in dev['reviews']]))
    write_table(out/'splits.csv',stats)
    write_table(out/'label-distribution.csv',distribution)
    write_table(out/'tfidf-pairs.csv',cpu_pairs)
    plot(distribution[:10],out)
    bi=json.loads((out/'metrics.json').read_text())
    v3=Path(__file__).parent/'v3'
    vd,vt=[json.loads((v3/(split+'.json')).read_text()) for split in ('Dev','Test')]
    historical=json.loads((Path(__file__).parent/'phobert-history.json').read_text())
    write_table(out/'comparison.csv',[
        dict(model='TF-IDF + Logistic Regression',dev=scores['Dev'],test=scores['Test'],source='web weights'),
        dict(model='fastText + BiLSTM',dev=bi['Dev']['joint_macro_f1_30'],test=bi['Test']['joint_macro_f1_30'],source='selected on Dev'),
        historical,
        dict(model='BamiBERT Specialist',dev=release['joint_macro_f1_30'],test=release['test_joint_macro_f1_30'],source=release['model_sha256']),
        dict(model='BamiBERT v2.2',dev=vd['baseline']['macro']/100,test=vt['baseline']['macro']/100,source='research/v3 baseline replay'),
        dict(model='Fusion v3',dev='',test=vt['fusion']['macro']/100,source='research/v3 Test replay - Dev used for fitting')])
    errors=[]
    for r in dev['reviews']:
        for j,(y,p) in enumerate(zip(r['gold'],r['pred'])):
            if y!=p:
                kind='spurious' if y==0 else 'missed' if p==0 else 'polarity'
                errors.append(dict(review_id=r['id'],aspect=ASPECTS[j],gold=LABELS[y],
                                   prediction=LABELS[p],error=kind,review=r['text']))
    write_table(out/'bami-dev-errors.csv',errors)


if __name__=='__main__':
    main()
