"""Portable CPU baseline trained on the original Train split."""
import gzip
import json
import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ASPECTS = ["BATTERY","CAMERA","DESIGN","FEATURES","GENERAL","PERFORMANCE","PRICE","SCREEN","SER&ACC","STORAGE"]
LABELS = ["NONE","Negative","Neutral","Positive"]

def features(text):
    words = re.findall(r"\w+|[^\w\s]", unicodedata.normalize("NFC", text).lower())
    return Counter(words + [a+" "+b for a,b in zip(words,words[1:])])

@lru_cache(maxsize=1)
def parameters():
    with gzip.open(ROOT/"model_cpu.json.gz","rt",encoding="utf8") as f:
        return json.load(f)

def predict(text):
    p = parameters()
    counts = features(text)
    vector = [(p["vocab"][term], (1+math.log(n))*p["idf"][p["vocab"][term]])
              for term,n in counts.items() if term in p["vocab"]]
    norm = math.sqrt(sum(x*x for _,x in vector)) or 1
    probabilities, labels = [], []
    for weights, intercept in zip(p["coef"],p["bias"]):
        scores = [b+sum(row[i]*v/norm for i,v in vector) for b,row in zip(intercept,weights)]
        exps = [math.exp(s-max(scores)) for s in scores]
        probabilities.append([x/sum(exps) for x in exps])
        labels.append(LABELS[scores.index(max(scores))])
    return dict(aspects=ASPECTS, labels=labels, probabilities=probabilities, truncated=False, model="TF-IDF Logistic")
