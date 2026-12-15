let lexicalWeights;
async function fuse(row) {
  if (!lexicalWeights) {
    const bytes = await (await asset('../weights.json')).arrayBuffer();
    if (await checksum(bytes) !== spec.lex_sha256) throw Error('TF-IDF checksum mismatch');
    lexicalWeights = JSON.parse(new TextDecoder().decode(bytes));
  }
  const lex = ReviewLensCPU.predict(row.review, lexicalWeights);
  const w = spec.weights, log = x => Math.log(Math.max(1e-12,x));
  const probabilities = row.probabilities.map((p,a)=>{
    const s=p.map((v,c)=>w[0]*log(v)+w[1]*log(lex.probabilities[a][c])+w[2+c]
      +(c===0?spec.shift:c===2?spec.neutral:0));
    const top=Math.max(...s), exp=s.map(v=>Math.exp(v-top)), total=exp.reduce((v,t)=>v+t,0);
    return exp.map(v=>v/total);
  });
  const chosen=probabilities.map(p=>labels[p.indexOf(Math.max(...p))]);
  return {...row,baseLabels:row.labels,labels:chosen,probabilities,method:'fusion'};
}
