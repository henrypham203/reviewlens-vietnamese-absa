// Invoke the shipped browser predictor with its own weights, without a browser.
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const [assets] = process.argv.slice(2);
const source = fs.readFileSync(path.join(assets, 'predict.js'), 'utf8');
const model = vm.runInNewContext(source + ';ReviewLensCPU');
const weights = JSON.parse(fs.readFileSync(path.join(assets, 'weights.json')));
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const labels = ['NONE', 'Negative', 'Neutral', 'Positive'];
process.stdout.write(JSON.stringify(input.map(review =>
  model.predict(review, weights).labels.map(label => labels.indexOf(label))
)));
