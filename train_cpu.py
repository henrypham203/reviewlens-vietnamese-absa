"""Rebuild the portable baseline and evaluate it on Dev."""
import gzip,json,re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from lexical import features, ASPECTS, LABELS, ROOT
from evaluate import summarize

def labels(raw):
    row=[0]*len(ASPECTS)
    for key,value in re.findall(r'\{([^#{}]+)#([^{}]+)\}',raw):
        row[ASPECTS.index(key)]=LABELS.index(value)
    return row

def tokens(text):
    return features(text).elements()

def main():
    train=pd.read_csv(ROOT/'data/Train.csv')
    dev=pd.read_csv(ROOT/'data/Dev.csv')
    y=np.array([labels(t) for t in train.label])
    gold=np.array([labels(t) for t in dev.label])
    vec=TfidfVectorizer(analyzer=tokens,min_df=2,max_features=18000,sublinear_tf=True)
    x=vec.fit_transform(train.comment)
    dx=vec.transform(dev.comment)
    config=dict(vocab={k:int(i) for k,i in vec.vocabulary_.items()},idf=vec.idf_.round(8).tolist(),coef=[],bias=[])
    logits=[]
    for j in range(len(ASPECTS)):
        clf=LogisticRegression(C=6,class_weight='balanced',max_iter=300,random_state=42).fit(x,y[:,j])
        assert clf.classes_.tolist()==list(range(4))
        logits.append(clf.decision_function(dx))
        config['coef'].append(clf.coef_.round(7).tolist())
        config['bias'].append(clf.intercept_.round(7).tolist())
    with gzip.open(ROOT/'model_cpu.json.gz','wt',encoding='utf8') as f:
        json.dump(config,f,separators=(',',':'),ensure_ascii=False)
    z=np.stack(logits,axis=1)
    (ROOT/'reports/cpu_dev.json').write_text(json.dumps(summarize(gold,z.argmax(-1)),indent=2))
    return z,gold
if __name__=='__main__':
    main()
