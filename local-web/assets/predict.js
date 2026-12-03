'use strict';
const ReviewLensCPU = (() => {
  const aspects = ['BATTERY','CAMERA','DESIGN','FEATURES','GENERAL','PERFORMANCE','PRICE','SCREEN','SER&ACC','STORAGE'];
  const classes = ['NONE','Negative','Neutral','Positive'];
  let loading;
  async function weights(){
    if(!loading) loading = fetch('./assets/weights.json').then(r=>{
      if(!r.ok) throw Error('Không tải được mô hình CPU.');
      return r.json();
    }).catch(e=>{loading=null;throw e;});
    return loading;
  }
  function predict(review, p){
    const words = review.normalize('NFC').toLowerCase().match(/[\p{L}\p{N}_]+|[^\p{L}\p{N}_\s]/gu) || [];
    const counts = new Map();
    function add(term){counts.set(term,(counts.get(term)||0)+1);}
    words.forEach((w,i)=>{add(w);if(i)add(words[i-1]+' '+w);});
    const vector = [];
    for(const [term,n] of counts){
      if(Object.hasOwn(p.vocab,term)){
        const i=p.vocab[term];
        vector.push([i,(1+Math.log(n))*p.idf[i]]);
      }
    }
    const norm=Math.sqrt(vector.reduce((sum,[,v])=>sum+v*v,0))||1;
    const probabilities=p.coef.map((rows,j)=>{
      const scores=rows.map((row,k)=>p.bias[j][k]+vector.reduce((sum,[i,v])=>sum+row[i]*v/norm,0));
      const max=Math.max(...scores), exp=scores.map(v=>Math.exp(v-max)), sum=exp.reduce((a,b)=>a+b,0);
      return exp.map(v=>v/sum);
    });
    return {aspects,labels:probabilities.map(row=>classes[row.indexOf(Math.max(...row))]),probabilities,truncated:false,model:'TF-IDF Logistic'};
  }
  async function batch(reviews){
    if(reviews.some(r=>!r.review.trim()||r.review.length>10000)) throw Error('Mỗi bình luận cần 1–10.000 ký tự.');
    const model=await weights();
    return reviews.map(r=>({...r,...predict(r.review,model)}));
  }
  return {batch,predict};
})();
