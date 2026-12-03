"""Export the 12 pretrained BamiBERT layers for ReviewLens Web."""
import sys
from pathlib import Path
import torch
from torch import nn
from safetensors.torch import load_file
from onnxruntime.quantization import quantize_dynamic, QuantType

class Encoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        def norm(name):
            layer = nn.LayerNorm(768, eps=1e-5)
            layer.load_state_dict({s:weights[name+'.'+s] for s in ('weight','bias')})
            return layer
        def linear(name):
            w = weights[name+'.weight']
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.load_state_dict({s:weights[name+'.'+s] for s in ('weight','bias')})
            return layer
        emb = 'roberta.embeddings.'
        self.word = nn.Embedding.from_pretrained(weights[emb+'word_embeddings.weight'])
        self.pos = nn.Embedding.from_pretrained(weights[emb+'position_embeddings.weight'][:132])
        self.register_buffer('segment', weights[emb+'token_type_embeddings.weight'][0])
        self.norm = norm(emb+'LayerNorm')
        self.layers = nn.ModuleList()
        for i in range(12):
            p = f'roberta.encoder.layer.{i}.'
            self.layers.append(nn.ModuleDict({k:linear(p+n) for k,n in {
                'q':'attention.self.query','k':'attention.self.key','v':'attention.self.value',
                'out':'attention.output.dense','up':'intermediate.dense','down':'output.dense'}.items()} |
                {'norm1':norm(p+'attention.output.LayerNorm'),'norm2':norm(p+'output.LayerNorm')}))
    def forward(self, ids):
        valid = ids.ne(1).long()
        x = self.norm(self.word(ids)+self.segment+self.pos(valid.cumsum(1)*valid+1))
        batch, length = ids.shape
        for m in self.layers:
            def heads(layer):
                return layer(x).reshape(batch,length,12,64).transpose(1,2)
            scores = (heads(m['q']) @ heads(m['k']).transpose(-1,-2))/8.0
            attention = (scores+(valid[:,None,None,:]-1)*10000.0).softmax(-1)
            context = (attention @ heads(m['v'])).transpose(1,2).reshape(batch,length,768)
            x = m['norm1'](x+m['out'](context))
            x = m['norm2'](x+m['down'](nn.functional.gelu(m['up'](x))))
        return x

if __name__=='__main__':
    root=Path(sys.argv[1])
    model=Encoder(load_file(str(root/'model.safetensors'))).eval()
    # Dynamic int8 quantization is used by both training feature extraction and web inference.
    torch.onnx.export(model,torch.tensor([[0,45,2]]), 'encoder-fp32.onnx',opset_version=17,
        input_names=['ids'],output_names=['hidden'],dynamic_axes={'ids':{0:'batch',1:'length'},'hidden':{0:'batch',1:'length'}})
    quantize_dynamic('encoder-fp32.onnx','encoder.onnx',weight_type=QuantType.QInt8,
                     op_types_to_quantize=['MatMul','Gather'])
