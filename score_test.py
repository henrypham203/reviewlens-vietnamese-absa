"""Evaluate one frozen BamiBERT on the official Test split."""
import argparse,hashlib,json,re
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import summarize,ASPECTS,LABELS

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,default=Path('model'))
    ap.add_argument('--data',type=Path,default=Path('data/Test.csv'))
    ap.add_argument('--out',type=Path,required=True)
    a=ap.parse_args()
    if hashlib.sha256(a.data.read_bytes()).hexdigest()!='a30901f08b907f2a9df094626dbe96dcdfb01845fa7d152408aff20bc9785bd9':
        ap.error('Test.csv checksum mismatch')
    from inference import Predictor
    model=Predictor(a.model)
    if model.aspects!=ASPECTS or model.labels!=LABELS: raise ValueError('Label order mismatch')
    df=pd.read_csv(a.data)
    y=np.zeros((len(df),10),dtype=int)
    pred=np.empty_like(y)
    probabilities=[]
    for i,(text,raw) in enumerate(zip(df.comment,df.label)):
        for key,label in re.findall(r'\{([^#{}]+)#([^{}]+)\}',raw):
            y[i,ASPECTS.index(key)]=LABELS.index(label)
        result=model.predict(text)
        pred[i]=[LABELS.index(label) for label in result['labels']]
        probabilities.append(result['probabilities'])
    sha=json.loads((a.model/'frozen_manifest.json').read_text())['model_sha256']
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'test_metrics.json').write_text(json.dumps(dict(model_sha256=sha,**summarize(y,pred)),indent=2))
    np.savez_compressed(a.out/'test_predictions.npz',probabilities=probabilities,y=y,pred=pred,model_sha=sha)
if __name__=='__main__':main()
