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


for(const split of ['Dev','Test']){
 const rows=await csv('dataset-v1/original/'+split+'.csv');
 const log=(await fs.readFile('../paper/'+split+'.jsonl','utf8')).trim().split('\n').map(JSON.parse);
 const diffs=[];
 for(const [i,r] of log.entries()){
   if(r.route==='specialist')continue;
   const [p]=await predict([rows[i].comment],'web-bami');
   diffs.push({i,old:p.labels,new:r.pred});
 }
 await fs.writeFile('../paper/'+split+'-overrides.json',JSON.stringify(diffs));
}
