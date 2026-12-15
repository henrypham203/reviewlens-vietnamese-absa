const fs=require('node:fs'),vm=require('node:vm');
const root='local-web/assets/';
const cpu=vm.runInNewContext(fs.readFileSync(root+'predict.js','utf8')+';ReviewLensCPU');
const weights=JSON.parse(fs.readFileSync(root+'weights.json'));
for(const review of JSON.parse(fs.readFileSync(0,'utf8')))console.log(JSON.stringify(cpu.predict(review,weights).probabilities));
