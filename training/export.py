from train import Head,Encoder,torch,load_file,Path
from onnxruntime.quantization import quantize_dynamic,QuantType
import sys
torch.set_num_threads(3)
state=load_file(sys.argv[1]);model=Encoder(load_file('../backbone/model.safetensors')).eval()
for i in range(4):
    prefix=f'blocks.{i}.';model.layers[8+i].load_state_dict({k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)})
head=Head().eval();head.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('head.')})
torch.onnx.export(model,torch.tensor([[0,3,2]]),'encoder-fp32.onnx',opset_version=17,input_names=['ids'],output_names=['hidden'],dynamic_axes={'ids':{0:'batch',1:'length'},'hidden':{0:'batch',1:'length'}})
quantize_dynamic('encoder-fp32.onnx','encoder.onnx',weight_type=QuantType.QInt8,per_channel=True,op_types_to_quantize=['MatMul','Gather'])
torch.onnx.export(head,(torch.rand(1,4,768),torch.ones(1,4,dtype=torch.bool)),'head.onnx',opset_version=17,input_names=['hidden','mask'],output_names=['logits'],dynamic_axes={'hidden':{0:'batch',1:'length'},'mask':{0:'batch',1:'length'},'logits':{0:'batch'}})
