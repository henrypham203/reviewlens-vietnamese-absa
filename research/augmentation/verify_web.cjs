/* Compare serialized ONNX head in the deployment WASM runtime on all Dev reviews. */
const fs=require('fs'),path=require('path');
async function run(){
 const [vendor,head,dest]=process.argv.slice(2),ort=require(path.resolve(vendor,'ort.wasm.min.js'));
 ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=path.resolve(vendor)+'/';
 const session=await ort.InferenceSession.create(fs.readFileSync(head),{executionProviders:['wasm']});
 const rows=JSON.parse(fs.readFileSync('rows.json')),pred=[];
 for(let i=0;i<rows.length;i++){
  if(rows[i].split!=='Dev')continue;
  const buf=fs.readFileSync('cache/'+i+'.f32');
  const data=new Float32Array(buf.buffer,buf.byteOffset,buf.byteLength/4);
  const n=data.length/768,shape=[1,n];
  const {logits}=await session.run({hidden:new ort.Tensor('float32',data,[1,n,768]),mask:new ort.Tensor('bool',new Uint8Array(n).fill(1),shape)});
  const p=[];for(let a=0;a<10;a++){const z=Array.from(logits.data.slice(4*a,4*a+4));p.push(z.indexOf(Math.max(...z)));}
  pred.push(p);
 }
 fs.writeFileSync(dest,JSON.stringify(pred));
}
run().catch(e=>{console.error(e);process.exitCode=1});
