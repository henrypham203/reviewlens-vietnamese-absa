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
await import('../../local-web/assets/bami/study-worker.mjs');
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

const split=process.argv[2];
const rows=await csv('dataset-v1/original/'+split+'.csv');
const file=await fs.open('../paper/'+split+'.jsonl','w');
for(let i=0;i<rows.length;i+=12){
 const batch=rows.slice(i,i+12), out=await predict(batch.map(r=>r.comment),'short-hybrid');
 await file.write(batch.map((r,j)=>JSON.stringify({gold:pairs(r.label),pred:out[j].labels,route:out[j].method??'specialist'})).join('\n')+'\n');
}
await file.close();
