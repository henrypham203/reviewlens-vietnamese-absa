/* Offline, batch-one WASM benchmark. Network transfer and UI rendering are excluded. */
const fs=require('node:fs'), path=require('node:path');
const os=require('node:os'),{performance}=require('node:perf_hooks');
async function main(){
 const [vendor,assets,model,head]=process.argv.slice(2);
 const t0=performance.now();
 const ort=require(path.resolve(vendor,'ort.wasm.min.js'));
 ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=path.resolve(vendor)+'/';
 const {Tokenizer}=await import(require('node:url').pathToFileURL(path.resolve(assets,'tokenizers.min.mjs')));
 const tok=new Tokenizer(JSON.parse(fs.readFileSync(path.join(assets,'tokenizer.json'))),{tokenizer_class:'XLMRobertaTokenizer'});
 const options={executionProviders:['wasm']};
 const enc=await ort.InferenceSession.create(fs.readFileSync(model),options),classifier=await ort.InferenceSession.create(fs.readFileSync(head),options);
 const load=performance.now()-t0,rows=JSON.parse(fs.readFileSync('rows.json')).filter(r=>r.split==='Dev');
 const durations=[];
 for(let k=0;k<=60;k++){
  const t=performance.now(),ids=tok.encode(rows[(37*k)%rows.length].text.normalize('NFC').trim().replace(/\s+/gu,' ')).ids;
  if(ids.length>128)ids.splice(127,ids.length-127,2);
  const shape=[1,ids.length];
  const {hidden}=await enc.run({ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),shape)});
  await classifier.run({hidden,mask:new ort.Tensor('bool',new Uint8Array(ids.length).fill(1),shape)});
  durations.push(performance.now()-t);
 }
 const first=durations.shift();durations.sort((a,b)=>a-b);
 const m={node:process.version,platform:os.platform(),cpu:os.cpus()[0].model,threads:1,n:durations.length,wasm_session_start_ms:load,first_inference_ms:first,warm_p50_ms:durations[29],warm_p95_ms:durations[56],encoder_head_bytes:fs.statSync(model).size+fs.statSync(head).size,process_peak_rss_kib:process.resourceUsage().maxRSS};
 fs.writeFileSync('latency.json',JSON.stringify(m,null,2));console.log(m);
}
main().catch(e=>{console.error(e);process.exitCode=1});
