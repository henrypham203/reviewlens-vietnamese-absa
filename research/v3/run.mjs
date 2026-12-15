import {slangLabels} from '../../local-web/assets/bami/slang.mjs';
import {shortLabels} from '../../local-web/assets/bami/short-reviews.mjs';
// Run from the repository root with Node 22+; no network or third-party packages.
import fs from 'node:fs/promises';
import vm from 'node:vm';
const base = 'local-web/assets/bami/';
const release = JSON.parse(await fs.readFile(base+'release.json','utf8'));
const readCSV = vm.runInNewContext((await fs.readFile('local-web/assets/csv.js','utf8'))+'\nparseCSV');
globalThis.fetch = async url => new Response(await fs.readFile(new URL(url)));
let resolveJob;
globalThis.self = {postMessage(message){
  if (message.error) throw Error(message.error);
  if (message.results) resolveJob(message.results);
}};
await import('../../local-web/assets/bami/fusion-worker.mjs');
async function predict(texts, variant) {
  return new Promise(resolve=>{
    resolveJob=resolve;
    self.onmessage({data:{id:1,reviews:texts.map(review=>({review})),variant}});
  });
}
function pairs(tags){
  const out=release.aspects.map(()=>'NONE');
  for(const m of tags.matchAll(/\{([^#]+)#([^}]+)\}/g))out[release.aspects.indexOf(m[1])]=m[2];
  return out;
}
async function csv(path){
  const [keys,...rows]=readCSV(await fs.readFile(path,'utf8'));
  return rows.filter(r=>r.length===keys.length).map(r=>Object.fromEntries(keys.map((k,i)=>[k,r[i]])));
}
function equal(a,b){return a.every((v,i)=>v===b[i]);}
const [split,variant='short-hybrid',k='0',m='1']=process.argv.slice(2);
if(!['Dev','Test'].includes(split)) throw Error('Dev or Test');
const data=await csv('dataset-v1/original/'+split+'.csv');
const rows=data.map((r,i)=>({...r,i})).filter(r=>r.i%m==k);
for(let i=0;i<rows.length;i+=8){
 const b=rows.slice(i,i+8),out=await predict(b.map(r=>r.comment),variant);
 out.forEach((r,j)=>console.log(JSON.stringify({i:b[j].i,gold:pairs(b[j].label),pred:r.labels,route:r.method||'specialist',base:r.baseLabels||r.labels,p:r.probabilities,truncated:r.truncated})));
}
