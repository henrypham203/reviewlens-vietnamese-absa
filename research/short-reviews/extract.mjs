// Extract pooled, released encoder states for the short-text classifier (Node 22+).
import fs from 'node:fs/promises';
import zlib from 'node:zlib';
import vm from 'node:vm';
import * as ort from '../../local-web/assets/bami/ort.wasm.min.mjs';
import {Tokenizer} from '../../local-web/assets/bami/tokenizers.min.mjs';
const root=new URL('../../local-web/assets/bami/', import.meta.url);
const read=name=>fs.readFile(new URL(name, root));
const csv=vm.runInNewContext(await fs.readFile('local-web/assets/csv.js','utf8')+'\nparseCSV');
const tokenizer=new Tokenizer(JSON.parse(await read('tokenizer.json')),{tokenizer_class:'XLMRobertaTokenizer'});
ort.env.wasm.numThreads=1; ort.env.wasm.wasmPaths=root.href;
const manifest=JSON.parse(await read('encoder.json'));
const bytes=Buffer.concat(await Promise.all(manifest.parts.map(async p=>zlib.gunzipSync(await read(p)))));
const session=await ort.InferenceSession.create(bytes,{executionProviders:['wasm']});
const out=await fs.open(process.argv[2],'w');
try {
 for(const [path,limit] of [['research/short-reviews/Train-short.csv',12],['dataset-v1/original/Train.csv',12]]){
  const [header,...rows]=csv(await fs.readFile(path,'utf8'));
  for(const row of rows){
   const text=row[header.indexOf('comment')]?.trim();
   if(!text||text.split(/\s+/).length>limit)continue;
   const ids=tokenizer.encode(text.normalize('NFC').replace(/\s+/gu,' ')).ids;
   if(ids.length>128)continue;
   const {hidden}=await session.run({ids:new ort.Tensor('int64',BigInt64Array.from(ids,BigInt),[1,ids.length])});
   const vector=Array.from(hidden.data.slice(0,768),v=>+v.toFixed(5));
   await out.write(JSON.stringify([row[header.indexOf('label')],vector])+'\n');
  }
 }
}finally{await out.close();}
