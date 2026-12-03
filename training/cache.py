import gzip,json,sys
from pathlib import Path
import numpy as np,onnx,onnxruntime as ort
from tokenizers import Tokenizer

from train_head import encode_split
base=Path('../dist/assets/bami')
data=b''.join(gzip.decompress((base/n).read_bytes()) for n in json.loads((base/'encoder.json').read_text())['parts'])
m=onnx.load_from_string(data);del data
name='/norm2_7/LayerNormalization_output_0';wanted={name};keep=[]
for n in reversed(m.graph.node):
 if wanted.intersection(n.output):keep.append(n);wanted.update(n.input)
del m.graph.node[:];m.graph.node.extend(reversed(keep))
weights=[w for w in m.graph.initializer if w.name in wanted];del m.graph.initializer[:];m.graph.initializer.extend(weights)
del m.graph.output[:];m.graph.output.append(onnx.helper.make_tensor_value_info(name,onnx.TensorProto.FLOAT,['batch','length',768]))
opt=ort.SessionOptions();opt.intra_op_num_threads=7
session=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
tok=Tokenizer.from_file('../backbone/tokenizer.json');tok.enable_truncation(128)
for split in ('Train','Dev'):
 f,l,y=encode_split(split,Path(sys.argv[1]),tok,session);np.savez(split+'.npz',l=l,y=y.numpy())
