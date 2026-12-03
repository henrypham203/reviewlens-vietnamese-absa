"""Export seed-42 real+synthetic adaptation; fingerprint exact Web artifacts."""
import hashlib,json,sys,torch
from pathlib import Path
from safetensors.torch import load_file
from experiment import Head
checkpoint,out,release=map(Path,sys.argv[1:4])
out.mkdir(parents=True,exist_ok=True)
p=out/'adapted-head.onnx'
head=Head().eval();head.load_state_dict(load_file(str(checkpoint)))
torch.onnx.export(head,(torch.zeros(1,4,768),torch.ones(1,4,dtype=torch.bool)),str(p),opset_version=17,input_names=['hidden','mask'],output_names=['logits'],dynamic_axes={'hidden':{0:'batch',1:'length'},'mask':{0:'batch',1:'length'},'logits':{0:'batch'}})
data=json.loads(release.read_text())
sha=hashlib.sha256(p.read_bytes()).hexdigest()
name=f'adapted-head-{sha[:16]}.onnx';p.rename(out/name)
digest=hashlib.sha256((data['encoder_sha256']+sha+data['tokenizer_sha256']).encode()).hexdigest()
meta=dict(parent=data['model_sha256'],head=name,head_sha256=sha,model_sha256=digest)
(out/'adaptation.json').write_text(json.dumps(meta,indent=2)+'\n')
