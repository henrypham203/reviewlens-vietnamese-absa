"""Fit ten four-class heads to released BamiBERT first-token states, using Train only."""
import base64, hashlib, json, re, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

root=Path(__file__).resolve().parents[2]
assets=root/'local-web/assets/bami'
meta=json.loads((assets/'release.json').read_text())
rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
features=np.array([r[1] for r in rows],dtype=np.float64)
labels=np.zeros((len(rows),10),dtype=int)
for i,(tags,_) in enumerate(rows):
    for aspect,polarity in re.findall(r'\{([^#{}]+)#([^{}]+)\}',tags):
        labels[i,meta['aspects'].index(aspect)]=meta['labels'].index(polarity)
# Standardize and fold normalization into exported coefficients.
mean=features.mean(axis=0)
scale=features.std(axis=0).clip(.1)
X=(features-mean)/scale
weights=[]
bias=[]
for j in range(10):
    model=LogisticRegression(C=.08,max_iter=500,solver='lbfgs').fit(X,labels[:,j])
    assert list(model.classes_)==[0,1,2,3]
    w=model.coef_/scale
    weights.extend(w.round(7).tolist())
    bias.extend((model.intercept_-w@mean).round(7).tolist())
matrix=np.array(weights)
factor=np.maximum(np.abs(matrix).max(axis=1),1e-9)/127
packed=np.rint(matrix/factor[:,None]).astype('int8')
out=dict(weights=base64.b64encode(packed.tobytes()).decode(),scale=factor.tolist(),bias=bias,encoder=meta['encoder_sha256'])
(assets/'short-head.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
files=['study-worker.mjs','release.json','short-reviews.mjs','short-head.json','short-lexicon.json']
hashes={name:hashlib.sha256((assets/name).read_bytes()).hexdigest() for name in files}
version=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
(assets/'short-release.json').write_text(json.dumps(dict(sha256=version,parent=meta['model_sha256'],parts=hashes),indent=2)+'\n')
