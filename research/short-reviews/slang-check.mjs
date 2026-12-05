// Run with: node research/short-reviews/slang-check.mjs (repository root).
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {slangLabels} from '../../local-web/assets/bami/slang.mjs';
import {shortLabels} from '../../local-web/assets/bami/short-reviews.mjs';
const root='local-web/assets/bami/';
const {aspects}=JSON.parse(fs.readFileSync(root+'release.json'));
const lex=JSON.parse(fs.readFileSync(root+'short-lexicon.json'));
const ordinary=s=>shortLabels(s,lex,aspects);
const check=(text,want)=>{
  const out=ordinary(text)??slangLabels(text,aspects,ordinary);
  const actual=out?.flatMap((y,i)=>y==='NONE'?[]:[aspects[i]+':'+y]).sort()??null;
  assert.deepEqual(actual,want?.split(',').filter(Boolean).sort()??null,text);
};
const inputs=[
 ['như cặc','GENERAL:Negative'],['như qq','GENERAL:Negative'],['nhu cac!','GENERAL:Negative'],
 ['ngon vcl','GENERAL:Positive'],['tàm tạm','GENERAL:Neutral'],['không tốt','GENERAL:Negative'],
 ['đáng mua','GENERAL:Positive'],['chụp như cặc','CAMERA:Negative'],['pin như cặc','BATTERY:Negative'],
 ['như cặc?',null],['như trong ảnh',null],
 ['điện thoại như lồn','GENERAL:Negative'],['chụp như qq','CAMERA:Negative'],
 ['chụp đẹp vcl','CAMERA:Positive'],['pin trâu vãi mà chụp như qq','BATTERY:Positive,CAMERA:Negative'],
 ['pin trâu vãi mà chụp cũng nét','BATTERY:Positive,CAMERA:Positive'],
 ['đm máy lag vl','PERFORMANCE:Negative'],['đt xấu vãi','DESIGN:Negative'],
 ['CAM KO NÉT VL','CAMERA:Negative'],['điện thoại này như cái quần què','GENERAL:Negative'],
 ['mở khoá tay mãi mới ăn','FEATURES:Negative'],['màn nét căng','SCREEN:Positive'],
 ['giá chát vkl','PRICE:Negative'],['nhân viên có tâm phết','SER&ACC:Positive'],
 ['bộ nhớ bé tí','STORAGE:Negative'],['máy khum ngon','GENERAL:Negative'],
 ['camera đéo đẹp vcl','CAMERA:Negative'],['giá cũng tàm tạm','PRICE:Neutral'],
 ['vcl',''],['ĐM!',''],['wtf',''],['chup nhu qq','CAMERA:Negative'],
 ['chụp đẹp vcl?',null],['cam nét mà cam mờ',null],['máy như lời quảng cáo',null],
 ['pin trâu vãi nhưng chưa test camera',null],['trông giống pin dự phòng',null],
 ['máy chạy mượt mà nhưng pin yếu vl','PERFORMANCE:Positive,BATTERY:Negative'],
 ['điện thoại xấu','DESIGN:Negative'],['wifi chập chờn vãi','FEATURES:Negative']
];
for(const [text,want] of inputs)check(text,want);
const subjects=['pin','cam','thiết kế','wifi','điện thoại','hiệu năng','giá','màn hình','dịch vụ','bộ nhớ'];
for(const [i,subject] of subjects.entries()){
 for(const [opinion,y] of [['ngon','Positive'],['như qq','Negative'],['tàm tạm','Neutral']]){
  for(const intensifier of ['vl','vcl','phết','thiệt sự']){
    check(subject+' '+opinion+' '+intensifier,aspects[i]+':'+y);
  }
 }
}
console.log(inputs.length+' targeted cases and 120 generated combinations passed.');
