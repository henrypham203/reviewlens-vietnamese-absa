import {slangLabels} from './slang.mjs?v=21g';
import {shortLabels, shortHeadPrediction} from './short-reviews.mjs';
import * as ort from './ort.wasm.min.mjs';
import {Tokenizer} from './tokenizers.min.mjs';

ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('./', import.meta.url).href;
const aspects = ['BATTERY','CAMERA','DESIGN','FEATURES','GENERAL','PERFORMANCE','PRICE','SCREEN','SER&ACC','STORAGE'];
const labels = ['NONE','Negative','Neutral','Positive'];
let model;
let adaptedHead;
let shortLexicon, shortHead;
let shortRelease;
async function shortAsset(name) {
  const bytes=await (await asset(name)).arrayBuffer();
  if(await checksum(bytes)!==shortRelease.parts[name]) throw Error('Short-review asset checksum mismatch: '+name);
  return JSON.parse(new TextDecoder().decode(bytes));
}

async function asset(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw Error('Không tải được thành phần mô hình (' + response.status + '). Hãy thử lại.');
  return response;
}
async function checksum(bytes) {
  const digest = await crypto.subtle.digest('SHA-256',bytes);
  return Array.from(new Uint8Array(digest), b => b.toString(16).padStart(2,'0')).join('');
}
async function load(progress) {
  const manifest = await (await asset('encoder.json')).json();
  const meta = await (await asset('release.json')).json();
  const buffer = new Uint8Array(manifest.bytes);
  let offset=0;
  for (const filename of manifest.parts) {
    const part=await asset(filename);
    const raw=await new Response(part.body.pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    buffer.set(new Uint8Array(raw),offset);
    offset+=raw.byteLength;
    progress('Đang tải BamiBERT · '+Math.round(100*offset/buffer.length)+'%');
  }
  const weights=await (await asset(meta.head)).arrayBuffer();
  if (offset!==buffer.length || await checksum(buffer)!==meta.encoder_sha256 || await checksum(weights)!==meta.head_sha256)
    throw Error('Tệp mô hình tải chưa đầy đủ. Hãy tải lại trang.');
  progress('Đang khởi tạo BamiBERT…');
  const tokenizer = new Tokenizer(await (await asset('tokenizer.json')).json(), {tokenizer_class:'XLMRobertaTokenizer'});
  const encoder=await ort.InferenceSession.create(buffer,{executionProviders:['wasm']});
  const head=await ort.InferenceSession.create(weights,{executionProviders:['wasm']});
  return {encoder, head, tokenizer, version:meta.model_sha256, parent:meta.parent_release};
}
async function chooseHead(runtime, variant) {
  if (variant !== 'adapted') return runtime;
  if (!adaptedHead) {
    const metadata = await (await asset('adaptation.json')).json();
    if (metadata.parent !== runtime.parent) throw Error('Incompatible BamiBERT checkpoint');
    const bytes = await (await asset(metadata.head)).arrayBuffer();
    if (await checksum(bytes) !== metadata.head_sha256) throw Error('Invalid checkpoint checksum');
    const head = await ort.InferenceSession.create(bytes, {executionProviders:['wasm']});
    adaptedHead = {head, version:metadata.model_sha256};
  }
  return {...runtime, ...adaptedHead};
}
async function predict(row, runtime, hybrid = false) {
  const text=row.review.normalize('NFC').trim().replace(/\s+/gu,' ');
  const ids=runtime.tokenizer.encode(text).ids;
  const truncated=ids.length>128;
  const input=truncated?[...ids.slice(0,127),2]:ids;
  const shape=[1,input.length];
  const encoded=await runtime.encoder.run({ids:new ort.Tensor('int64',BigInt64Array.from(input,BigInt),shape)});
  if (hybrid && text.split(/\s+/u).length <= 8 && !/[?,;？]|\b(?:nhưng|và)\b/u.test(text.toLowerCase())) {
    if (!shortHead) {
      const spec = await shortAsset('short-head.json');
      const bytes = Uint8Array.from(atob(spec.weights), c=>c.charCodeAt(0));
      shortHead = {...spec, weightBytes:new Int8Array(bytes.buffer)};
    }
    const extra = shortHeadPrediction(encoded.hidden.data, shortHead, aspects);
    if (extra) return {...row, aspects, ...extra, method:'short-head', truncated};
  }
  const result=await runtime.head.run({hidden:encoded.hidden,mask:new ort.Tensor('bool',new Uint8Array(input.length).fill(1),shape)});
  const scores=result.logits.data;
  const predicted=[],probabilities=[];
  for(let j=0;j<aspects.length;j++) {
    const values=Array.from(scores.slice(4*j,4*j+4));
    const max=Math.max(...values);
    const exp=values.map(x=>Math.exp(x-max));
    const sum=exp.reduce((a,b)=>a+b,0);
    probabilities.push(exp.map(x=>x/sum));
    predicted.push(labels[values.indexOf(max)]);
  }
  return {...row,aspects,labels:predicted,probabilities,truncated};
}
let queue=Promise.resolve();
self.onmessage=({data:{id,reviews,variant}})=>{
  queue=queue.then(async()=>{
    const progress=message=>self.postMessage({id,message});
    try {
      if (!model) model=await load(progress);
      const active = await chooseHead(model, variant);
      const results=[];
      for(const row of reviews) {
        progress('BamiBERT · bình luận '+(results.length+1)+'/'+reviews.length);
        if (variant === 'short-hybrid') {
          if (!shortRelease) shortRelease = await (await asset('short-release-v21.json')).json();
          if (shortRelease.parent !== active.version) throw Error('Short-review model version mismatch');
          if (!shortLexicon) shortLexicon = await shortAsset('short-lexicon.json');
          const ordinary = text => shortLabels(text, shortLexicon, aspects);
          const matched = ordinary(row.review) ?? slangLabels(row.review, aspects, ordinary);
          if (matched) {
            results.push({...row, aspects, labels:matched, probabilities:null, method:'short-pattern', truncated:false});
            continue;
          }
        }
        results.push(await predict(row,active,variant === 'short-hybrid'));
      }
      self.postMessage({id,results,version:variant === 'short-hybrid' ? shortRelease.sha256 : active.version});
    } catch(error) {
      self.postMessage({id,error:error.message||String(error)});
    }
  });
};
