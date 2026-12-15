'use strict';
const cpuVersion='3eb98423e3fbb82a2f1c07a48693adebba5a3b8560870215ea12929ce544a0c2';
let devData, uploaded=null;
function modelName(engine){
  if(engine === 'fusion') return 'Fusion v3';
  if(engine === 'short-hybrid') return 'BamiBERT v2.2';
  if(engine === 'adapted') return 'BamiBERT Adapted (experimental)';
  return engine === 'web-bami' ? 'BamiBERT Specialist' : 'TF-IDF Logistic';
}
async function runModel(reviews,engine,progress){
  if(engine==='fusion' || engine==='web-bami' || engine==='adapted' || engine==='short-hybrid'){
    const response=await ReviewLensBami.batch(reviews,progress,engine);
    return {rows:response.results,version:response.version};
  }
  return {rows:await ReviewLensCPU.batch(reviews),version:cpuVersion};
}
function readReviews(text){
  const rows=parseCSV(text), header=(rows.shift()||[]).map(x=>x.trim().toLowerCase());
  if(!header.includes('review')||new Set(header).size!==header.length)throw Error('Cần cột review và tên cột duy nhất.');
  if(!rows.length||rows.length>300)throw Error('Cần 1–300 dòng dữ liệu.');
  const ids=new Set();
  return rows.map((cells,i)=>{
    const line=i+2;
    if(cells.length!==header.length)throw Error('Dòng '+line+' lệch số cột. Dùng ngoặc kép nếu review chứa dấu phẩy.');
    const row=Object.fromEntries(header.map((h,j)=>[h,cells[j].trim()]));
    const id=row.review_id??String(i+1);
    if(!id||id.length>120||ids.has(id))throw Error('ID trống, trùng hoặc quá dài ở dòng '+line);
    if(!row.review||row.review.length>10000)throw Error('Nội dung trống hoặc quá dài ở dòng '+line);
    if(row.date&&(!/^\d{4}-\d{2}-\d{2}$/.test(row.date)||!Number.isFinite(Date.parse(row.date))||new Date(row.date).toISOString().slice(0,10)!==row.date))throw Error('Ngày không hợp lệ ở dòng '+line);
    ids.add(id);
    return {id,text:row.review,product:row.product||'',date:row.date||'',channel:row.channel||''};
  });
}
function csvDownload(name,rows){
  const cell=v=>{let s=String(v??'');if(/^\s*[=+@-]/.test(s))s="'"+s;return '"'+s.replaceAll('"','""')+'"';};
  const url=URL.createObjectURL(new Blob(['\ufeff'+rows.map(r=>r.map(cell).join(',')).join('\r\n')],{type:'text/csv;charset=utf-8'}));
  const a=Object.assign(document.createElement('a'),{href:url,download:name});a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function filterBatch(){
  if(uploaded){
    const from=$('from-date').value,to=$('to-date').value;
    const rows=uploaded.reviews.filter(r=>(!$('product').value||r.product===$('product').value)&&
      (!$('channel').value||r.channel===$('channel').value)&&(!from||r.date>=from)&&(!to||(r.date&&r.date<=to)));
    data={...uploaded,reviews:rows};
    $('scope-batch').textContent=from&&to&&from>to?'Khoảng ngày không hợp lệ.':fmt(rows.length)+' / '+fmt(uploaded.reviews.length)+' bình luận · '+uploaded.model+' · '+uploaded.version.slice(0,12);
  }else{data=devData;$('scope-batch').textContent='';}
  $('source-title').textContent=uploaded?uploaded.name:'UIT-ViSFD　/　TẬP DEV';
  $('metric-label').textContent=uploaded?'Quyết định đã kiểm tra':devData.model+' · Dev Macro-F1';
  $('metric').textContent=uploaded?fmt(data.reviews.reduce((n,r)=>n+r.gold.filter(v=>v!==null).length,0)):pct(devData.metrics.joint_macro_f1_30,2);
  $('dev-source-label').hidden=Boolean(uploaded);$('export-feedback').hidden=!uploaded;$('reset-batch').hidden=!uploaded;$('metadata-filters').hidden=!uploaded;
  setupMarketing();updateSummary();filterRows();window.dispatchEvent(new Event('reviewlens-batch'));
}
function editLabel(r,j){
  const sel=document.createElement('select');sel.setAttribute('aria-label','Nhãn kiểm tra '+r.id+' '+data.aspects[j]);
  sel.add(new Option('Chưa kiểm tra',''));names.forEach((v,k)=>sel.add(new Option(v,k)));sel.value=r.gold[j]??'';
  sel.onchange=()=>{r.gold[j]=sel.value===''?null:Number(sel.value);filterBatch();};return sel;
}
async function importBatch(file=$('batch-file').files[0]){
  const engine=$('batch-engine').value;
  if(!file){$('batch-status').textContent='Chọn tệp CSV trước.';return;}
  if(uploaded?.reviews.some(r=>r.gold.some(v=>v!==null))&&!confirm(ReviewLocale.translate('Thay lô sẽ xóa nhãn kiểm tra chưa tải xuống. Tiếp tục?')))return;
  $('sample-run').disabled=true;$('import-run').disabled=true;$('reset-batch').disabled=true;$('dev-source').disabled=true;
  try{
    if(file.size>5*1024*1024)throw Error('Tệp vượt 5 MB.');
    const rows=readReviews(await file.text());
    let version;
    for(let i=0;i<rows.length;i+=16){
      $('batch-status').textContent='Đang xử lý '+i+' / '+rows.length+'…';
      const part=rows.slice(i,i+16);
      const {rows:out,version:current}=await runModel(part.map(r=>({review_id:r.id,review:r.text})),engine,
        msg=>{$('batch-status').textContent=(i+1)+'–'+(i+part.length)+' / '+rows.length+' · '+msg;});
      if(version && version!==current)throw Error('Phiên bản mô hình thay đổi giữa lô.');
      version=current;
      out.forEach((o,k)=>{
        if(o.review_id!==part[k].id||JSON.stringify(o.aspects)!==JSON.stringify(devData.aspects))throw Error('Thứ tự kết quả không khớp.');
        const pred=o.labels.map(v=>devData.labels.indexOf(v));
        if(pred.length!==devData.aspects.length||pred.includes(-1))throw Error('Sai sơ đồ nhãn.');
        Object.assign(part[k],{route:o.method||(engine==='cpu'?'tfidf':'specialist'),base:o.baseLabels||null,pred,gold:pred.map(()=>null),confidence:pred.map((v,j)=>o.probabilities?.[j]?.[v] ?? null)});
      });
      await new Promise(resolve=>setTimeout(resolve,0));
    }
    uploaded={name:file.name,aspects:devData.aspects,labels:devData.labels,reviews:rows,model:modelName(engine),version};
    for(const id of ['product','channel']){
      const values=[...new Set(rows.map(r=>r[id]).filter(Boolean))].sort();
      $(id).replaceChildren(new Option('Tất cả',''),...values.map(v=>new Option(v,v)));
    }
    $('from-date').value=$('to-date').value='';resetTable();
    $('batch-status').textContent='Đã nạp '+file.name+'. Nhãn kiểm tra chỉ lưu trong phiên này; tải CSV trước khi đóng trang.';filterBatch();
  }catch(e){$('batch-status').textContent=e.message;}finally{$('sample-run').disabled=false;$('import-run').disabled=false;$('reset-batch').disabled=false;$('dev-source').disabled=false;}
}
function resetTable(){
  $('aspect').value=$('polarity').value='-1';$('filter').value='present';$('search').value='';
}
function initBatch(){
  devData=data;
  $('import-run').onclick=()=>importBatch();
  $('sample-run').onclick=async()=>{
    $('sample-run').disabled=true;
    $('import-run').disabled=true;
    try {
      const response=await fetch('./assets/reviews-example.csv');
      if(!response.ok)throw Error('Không tải được CSV mẫu.');
      await importBatch(new File([await response.blob()],'reviews-example.csv'));
    } catch(error) {
      $('batch-status').textContent=error.message;
    } finally {
      $('sample-run').disabled=false;
      $('import-run').disabled=false;
    }
  };
  $('reset-batch').onclick=()=>{
    if(uploaded.reviews.some(r=>r.gold.some(v=>v!==null))&&!confirm(ReviewLocale.translate('Đóng lô và xóa nhãn kiểm tra trong phiên này?')))return;
    uploaded=null;$('batch-file').value='';resetTable();filterBatch();$('batch-status').textContent='Đang xem dữ liệu Dev của '+devData.model+'.';
  };
  for(const id of ['product','channel','from-date','to-date'])$(id).onchange=filterBatch;
  $('export-feedback').onclick=()=>{
    const rows=[['source','model','sha256','review_id','review','aspect','prediction','human_label','product','date','channel']];
    for(const r of data.reviews)r.gold.forEach((y,j)=>{if(y!==null)rows.push([uploaded.name,uploaded.model,uploaded.version,r.id,r.text,data.aspects[j],data.labels[r.pred[j]],data.labels[y],r.product,r.date,r.channel]);});
    csvDownload('reviewlens-feedback.csv',rows);
  };

}
