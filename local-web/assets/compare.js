'use strict';
(async function comparePhones(){
 const source=$('cmp-source'),left=$('cmp-left'),right=$('cmp-right'),need=$('cmp-need'),out=$('cmp-output'),proof=$('cmp-proof');
 const tr=(vi,en)=>ReviewLocale.english?en:vi;
 const labels={BATTERY:['Pin','Battery'],CAMERA:['Camera','Camera'],DESIGN:['Thiết kế','Design'],FEATURES:['Tính năng','Features'],GENERAL:['Tổng thể','Overall'],PERFORMANCE:['Hiệu năng','Performance'],PRICE:['Giá','Price'],SCREEN:['Màn hình','Screen'],'SER&ACC':['Dịch vụ và phụ kiện','Service and accessories'],STORAGE:['Bộ nhớ','Storage']};
 const presets={gaming:['PERFORMANCE','BATTERY'],camera:['CAMERA','STORAGE'],battery:['BATTERY']};
 let demo,batch,lastBatch;
 function dataset(){if(source.value==='batch')return batch;
  if(!demo || source.value==='demo')return demo;
  return {...demo,reviews:demo.reviews.filter(r=>r.set===source.value)};}
 function products(data){return [...new Set((data?.reviews||[]).map(r=>r.product).filter(Boolean))].sort();}
 function chooseProducts(){
  const models=products(dataset()),a=left.value,b=right.value;
  for(const el of [left,right])el.replaceChildren(...models.map(v=>new Option(v,v)));
  left.value=models.includes(a)?a:models[0]||'';right.value=models.includes(b)&&b!==left.value?b:models.find(v=>v!==left.value)||'';
  distinct();render();
 }
 function distinct(){for(const el of [left,right])for(const o of el.options)o.disabled=o.value===(el===left?right:left).value;}
 function updateSource(){
  batch=typeof uploaded==='undefined'?null:uploaded;
  if(batch===lastBatch)return;
  lastBatch=batch;source.querySelector('[value="batch"]')?.remove();
  if(batch){source.add(new Option(batch.name,'batch'));source.value='batch';}
  else source.value='demo';
  chooseProducts();
 }
 function evidence(title,rows){
  proof.hidden=false;const h=proof.querySelector('h3');h.textContent=title+' ('+rows.length+')';
  proof.querySelector('ol').replaceChildren(...rows.map(r=>textEl('li',r.id+' · '+r.text)));
  h.focus();
 }
 function render(){
  const d=dataset();proof.hidden=true;out.replaceChildren();if(!d)return;
  const models=[left.value,right.value],sample=d.reviews.filter(r=>r.product);
  $('cmp-meta').textContent=source.value!=='batch'?d.reviews.length+tr(' bình luận UIT-ViSFD Train. Tên máy được xác định từ nội dung; demo dùng nhãn gốc. Mẫu chọn để minh họa.',' UIT-ViSFD Train reviews. Models were identified from the review text. This curated demo uses the original annotations.'):d.name+' · '+d.model+' · '+tr('Dùng nhãn mô hình trên toàn bộ lô. Số dòng thiếu tên máy: ','Model predictions across the whole batch. Rows missing a product: ')+(d.reviews.length-sample.length);
  if(products(d).length<2){out.textContent=tr('Cần ít nhất hai giá trị product khác nhau để so sánh.','At least two distinct product names are required.');return;}
  const table=document.createElement('table'),head=table.createTHead().insertRow(),body=table.createTBody();
  for(const v of [tr('Khía cạnh','Aspect'),...models])head.append(textEl('th',v));
  for(const a of presets[need.value]||d.aspects){
   const row=body.insertRow(),title=tr(...labels[a]),j=d.aspects.indexOf(a);
   row.append(textEl('th',title));
   for(const m of models){
    const mentions=sample.filter(r=>r.product===m&&r.pred[j]>0),negative=mentions.filter(r=>r.pred[j]===1),cell=row.insertCell();
    const rate=mentions.length?new Intl.NumberFormat(ReviewLocale.english?'en':'vi',{style:'percent',maximumFractionDigits:1}).format(negative.length/mentions.length):'—';
    for(const [caption,rs] of [[negative.length+'/'+mentions.length+' · '+rate+' '+tr('chê','negative'),negative],[tr('Xem lượt nhắc','View mentions')+' ('+mentions.length+')',mentions]]){
     const btn=textEl('button',caption);btn.type='button';btn.disabled=!rs.length;btn.onclick=()=>evidence(m+' · '+title+' · '+caption,rs);cell.append(btn);
    }
    if(mentions.length<5)cell.append(textEl('small',tr('Ít phản hồi (<5 lượt nhắc)','Limited sample (<5 mentions)')));
   }
  }
  out.append(table);
 }
 source.onchange=chooseProducts;need.onchange=render;
 for(const el of [left,right])el.onchange=()=>{distinct();render();};
 window.addEventListener('reviewlens-batch',updateSource);
 new MutationObserver(render).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
 try{
  const res=await fetch('./assets/compare-demo.json');if(!res.ok)throw Error();demo=await res.json();
  updateSource();chooseProducts();
 }catch{out.textContent=tr('Không tải được dữ liệu demo.','Could not load the demo.');}
})();
