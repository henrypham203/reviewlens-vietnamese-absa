"""Recover the verified baseline weights from the published Pages assets."""
from pathlib import Path
import gzip,hashlib,json,sys
import onnx
from onnx import numpy_helper
import torch
from safetensors.torch import save_file
d=Path(sys.argv[1]);m=json.loads((d/'release.json').read_text())
e=json.loads((d/'encoder.json').read_text());out=Path('encoder.onnx')
with out.open('wb') as f:
    for part in e['parts']:f.write(gzip.decompress((d/part).read_bytes()))
assert hashlib.sha256(out.read_bytes()).hexdigest()==m['encoder_sha256']
p=d/m['head'];assert hashlib.sha256(p.read_bytes()).hexdigest()==m['head_sha256']
weights={k.name:torch.from_numpy(numpy_helper.to_array(k).copy()) for k in onnx.load(p).graph.initializer}
# The three unlabelled ONNX matrices have distinct, validated shapes.
shape_keys={(768,160):'keys.0.weight',(160,10):'keys.2.weight',(1536,320):'h.0.weight'}
state={}
for name,weight in weights.items():
    if name.startswith('onnx::MatMul'):
        name=shape_keys[tuple(weight.shape)];weight=weight.T.contiguous()
    state['head.'+name]=weight
save_file(state,'baseline-head.safetensors')
