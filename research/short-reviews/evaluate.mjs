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
const lex=JSON.parse(await fs.readFile(base+'short-lexicon.json','utf8'));
const ordinary=text=>shortLabels(text,lex,release.aspects);
// Above the original 12-word gate only a complete slang match can change a row.
for(const split of ['Dev','Test']){
  const rows=await csv('dataset-v1/original/'+split+'.csv');
  const candidates=rows.filter(r=>r.comment.trim().split(/\s+/u).length<=12 || slangLabels(r.comment,release.aspects,ordinary));
  const old=await predict(candidates.map(r=>r.comment),'web-bami');
  const fresh=await predict(candidates.map(r=>r.comment),'short-hybrid');
  const counts=await csv(base+split.toLowerCase()+'-pairs.csv');
  let changed=0;
  for(let n=0;n<candidates.length;n++){
    if(equal(old[n].labels,fresh[n].labels))continue;
    changed++;
    const gold=pairs(candidates[n].label);
    for(const r of counts){
      const a=release.aspects.indexOf(r.aspect);
      for(const [pred,sign] of [[old[n].labels,-1],[fresh[n].labels,1]]){
        const y=gold[a]===r.polarity, p=pred[a]===r.polarity;
        const field=y&&p?'tp':p?'fp':y?'fn':null;
        if(field)r[field]=Number(r[field])+sign;
      }
    }
  }
  const macro=counts.reduce((sum,r)=>sum+2*r.tp/(2*r.tp+Number(r.fp)+Number(r.fn)||1),0)/30;
  console.log('UIT',split,rows.length,'checked',candidates.length,'changed',changed,'joint macro-F1',macro);
}
const dev=await csv('research/short-reviews/Dev-short.csv');
let devExact=0;
for(let i=0;i<dev.length;i+=64){
  const block=dev.slice(i,i+64);
  const predictions=await predict(block.map(r=>r.comment),'short-hybrid');
  devExact+=predictions.filter((r,j)=>equal(r.labels,pairs(block[j].label))).length;
}
console.log('Dev-short exact',devExact,'/',dev.length);
const phrases=await csv('research/short-reviews/Dev-paraphrase.csv');
for(const variant of ['web-bami','short-hybrid']){
 const pred=await predict(phrases.map(r=>r.comment),variant);
 console.log(variant,'paraphrases',pred.filter((r,i)=>equal(r.labels,pairs(phrases[i].label))).length,'/',phrases.length,'short head',pred.filter(r=>r.method==='short-head').length);
}
const challenge=await csv('research/short-reviews/challenge.csv');
for(const variant of ['web-bami','short-hybrid']){
 const result=await predict(challenge.map(r=>r.comment),variant);
 console.log(variant,'challenge exact',result.filter((r,i)=>equal(r.labels,pairs(challenge[i].label))).length,'/',result.length,'pattern hits',result.filter(r=>r.method==='short-pattern').length,'short head',result.filter(r=>r.method==='short-head').length);
 for(const [i,r] of result.entries()){
  if(variant==='short-hybrid' && !equal(r.labels,pairs(challenge[i].label)))console.log('Miss:',r.review,challenge[i].label,r.labels.join('/'));
 }
}
// Independent of UIT, these are deterministic integration regressions, not an accuracy sample.
const regressionRows=[
 ['điện thoại xấu','{DESIGN#Negative}'],['dien thoai xau','{DESIGN#Negative}'],
 ['Camera chụp xấu','{CAMERA#Negative}'],['pin yeu','{BATTERY#Negative}'],
 ['điện thoại đẹp','{DESIGN#Positive}'],['CAM KO NET','{CAMERA#Negative}'],
 ['Pin trâu nhưng camera mờ','{BATTERY#Positive};{CAMERA#Negative}'],
 ['máy chạy mượt mà nhưng pin yếu','{PERFORMANCE#Positive};{BATTERY#Negative}']
];
const regression=await predict(regressionRows.map(r=>r[0]),'short-hybrid');
for(const [i,r] of regression.entries()){
 if(!equal(r.labels,pairs(regressionRows[i][1])))throw Error('Regression: '+r.review);
}
console.log('Integration regressions passed:',regression.length);
const observed=await predict(['điện thoại xấu','Pin yếu','Camera chụp xấu','điện thoại đẹp','Pin dùng được cả ngày, nhưng camera chụp ban đêm hơi mờ.'],'short-hybrid');
for(const r of observed)console.log(r.review,r.aspects.flatMap((a,i)=>r.labels[i]==='NONE'?[]:[a+'#'+r.labels[i]]).join(' '),r.method??'specialist');
