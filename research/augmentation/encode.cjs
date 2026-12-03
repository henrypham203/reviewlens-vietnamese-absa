/* Cache exact browser-encoder states, one review at a time (dynamic int8). */
const fs=require('node:fs'), path=require('node:path');
const [vendor, assets,model,shardArg]=process.argv.slice(2);
const ort=require(path.resolve(vendor,'ort.wasm.min.js'));
ort.env.wasm.numThreads=1; ort.env.wasm.wasmPaths=path.resolve(vendor)+'/';
(async()=>{
 const {Tokenizer}=await import(require('node:url').pathToFileURL(path.resolve(assets,'tokenizers.min.mjs')));
 const tok=new Tokenizer(JSON.parse(fs.readFileSync(path.join(assets,'tokenizer.json'))),{tokenizer_class:'XLMRobertaTokenizer'});
 const sess=await ort.InferenceSession.create(fs.readFileSync(model),{executionProviders:['wasm']});
 const rows=JSON.parse(fs.readFileSync('rows.json'));
 fs.mkdirSync('cache',{recursive:true});
 for(let i=Number(shardArg);i<rows.length;i+=4){
  const dest='cache/'+i+'.f32'; if(fs.existsSync(dest))continue;
  const ids=tok.encode(rows[i].text.normalize('NFC').trim().replace(/\s+/gu,' ')).ids;
  if(ids.length>128)ids.splice(127,ids.length-127,2);
  const {hidden}=await sess.run({ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length])});
  fs.writeFileSync(dest+'.tmp',Buffer.from(hidden.data.buffer,hidden.data.byteOffset,hidden.data.byteLength));fs.renameSync(dest+'.tmp',dest);
 }
})().catch(e=>{console.error(e);process.exitCode=1});
