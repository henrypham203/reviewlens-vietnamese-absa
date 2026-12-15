'use strict';
const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString('vi-VN');
const pct = (n, digits=1) => (100*n).toLocaleString('vi-VN',{minimumFractionDigits:digits,maximumFractionDigits:digits})+'%';
const names = ['Không đề cập','Tiêu cực','Trung tính','Tích cực'];
const palette = ['#187554','#bc533c','#bc912a'];
const textEl = (tag,text) => Object.assign(document.createElement(tag),{textContent:text});
let data, matches=[], page=0;
const pageSize=10;
function donut(host, items, unit) {
  const total=items.reduce((sum,item)=>sum+item[1],0);
  const wrap=document.createElement('div'); wrap.className='ringrow';
  const ring=document.createElement('div'); ring.className='ring';
  let edge=0;
  const stops=items.map((item,i)=>{
    const start=edge; edge+=total?360*item[1]/total:0;
    return palette[i]+' '+start+'deg '+edge+'deg';
  });
  ring.style.background=total?'conic-gradient('+stops.join(',')+')':'#e3e7dd';
  const center=document.createElement('div'); center.className='ringinner';
  center.append(textEl('strong',fmt(total)),textEl('small',unit));ring.append(center);
  const list=document.createElement('ul');list.className='legend';
  items.forEach(([name,n],i)=>{
    const item=document.createElement('li'), label=textEl('span',name), dot=document.createElement('i');
    dot.style.background=palette[i];label.prepend(dot);
    if(host.id==='sentiment'){
      const button=textEl('button','');button.append(...label.childNodes);
      button.onclick=()=>openEvidence(Number($('aspect').value),[3,1,2][i]);label.append(button);
    }
    item.append(label,textEl('strong',fmt(n)+' · '+(total?pct(n/total):'—')));list.append(item);
  });
  wrap.append(ring,list);host.replaceChildren(wrap);
}
function chosen(j){return Number($('aspect').value)===-1 || Number($('aspect').value)===j;}
function updateSummary(){
  const sentiments=[0,0,0,0], errors=[0,0,0];
  for(const r of data.reviews) r.pred.forEach((p,j)=>{
    if(!chosen(j)) return;
    const y=r.gold[j];sentiments[p]++;
    if(y!==null && y!==p) errors[y===0?0:p===0?1:2]++;
  });
  donut($('sentiment'),[[names[3],sentiments[3]],[names[1],sentiments[1]],[names[2],sentiments[2]]],'lượt đề cập');
  if(uploaded && !data.reviews.some(r=>r.gold.some((y,j)=>y!==null && chosen(j)))){ $('errors').textContent='Chưa có nhãn đối chiếu cho phạm vi này.';return; }
  donut($('errors'),[['Dự đoán thừa',errors[0]],['Bỏ sót',errors[1]],['Sai cảm xúc',errors[2]]],'lỗi');
}
function filterRows(){
  const needle=$('search').value.trim().toLocaleLowerCase('vi'), mode=$('filter').value;
  matches=[];page=0;
  for(const r of data.reviews){
    if(needle && !(r.id+' '+r.text).toLocaleLowerCase('vi').includes(needle)) continue;
    r.pred.forEach((p,j)=>{
      if(!chosen(j) || ($('polarity').value !== '-1' && p !== Number($('polarity').value)) || (mode==='detected' && !p) || (mode==='wrong' && (p===r.gold[j] || r.gold[j]===null)) || (mode==='present' && !p && !r.gold[j]))return;
      matches.push([r,j]);
    });
  }
  $('scope').textContent=[ReviewLocale.originalText($('aspect').selectedOptions[0]),ReviewLocale.originalText($('polarity').selectedOptions[0]),ReviewLocale.originalText($('filter').selectedOptions[0])].join(' · ');
  drawRows();
}
function drawRows(){
  const start=page*pageSize;
  const lines=matches.slice(start,start+pageSize).map(([r,j])=>{
    const tr=document.createElement('tr'), cell=textEl('td',r.text);cell.prepend(textEl('small',r.id));
    const label=textEl('td',names[r.pred[j]]);label.className=r.gold[j]===null?'':r.gold[j]===r.pred[j]?'ok':'bad';
    const goldCell=document.createElement('td');goldCell.append(uploaded?editLabel(r,j):names[r.gold[j]]);
    tr.append(cell,textEl('td',viAspect[data.aspects[j]]),goldCell,label,textEl('td',r.confidence[j] == null ? 'Mẫu câu' : pct(r.confidence[j])));return tr;
  });
  $('rows').replaceChildren(...lines);$('range').textContent=matches.length?fmt(start+1)+'–'+fmt(start+lines.length)+' / '+fmt(matches.length)+' quyết định':'Không có kết quả phù hợp.';
  $('prev').disabled=page===0;$('next').disabled=start+pageSize>=matches.length;
}
function exportRows(){
  const rows=[['source','model','sha256','review_id','review','aspect','gold','pred','confidence','route','v22_reference','product','date','channel'],...matches.map(([r,j])=>[uploaded?.name??'UIT-ViSFD Dev',uploaded?.model??devData.model,uploaded?.version??data.model_sha,r.id,r.text,data.aspects[j],data.labels[r.gold[j]]??'',data.labels[r.pred[j]],r.confidence[j],r.route||'',r.base?.[j]??'',r.product,r.date,r.channel])];
  csvDownload(uploaded?'reviewlens-batch.csv':'reviewlens-dev.csv',rows);
}
async function analyze(){
  const views=$('input').value.split(/\r?\n/).map(s=>s.trim()).filter(Boolean);
  if(!views.length || views.length>32 || views.some(s=>s.length>10000)){ $('status').textContent='Nhập 1–32 dòng, mỗi dòng tối đa 10.000 ký tự.';return; }
  const engine=$('engine').value;$('run').disabled=true;$('status').textContent='Đang phân tích…';$('result').replaceChildren();
  try{
    const {rows:results,version}=await runModel(views.map((review,i)=>({review_id:String(i+1),review})),engine,msg=>{$('status').textContent=msg;});
    const counts=[0,0,0,0], details=[];
    for(const r of results){
      const box=document.createElement('details');box.className='live-item';box.open=views.length===1;
      box.append(textEl('summary',r.review+(r.truncated?' · đã cắt bớt token':'')));
      const list=document.createElement('ul');
      r.labels.forEach((v,j)=>{const i=['NONE','Negative','Neutral','Positive'].indexOf(v);counts[i]++;
        if (i === 0) return;
        list.append(textEl('li',viAspect[r.aspects[j]]+' · '+names[i]+' · '+(r.method === 'short-pattern' ? 'Mẫu câu' : pct(r.probabilities[j][i]))));});
      if (!list.children.length) list.append(textEl('li','Chưa phát hiện khía cạnh nào.'));
      box.append(list);
      if(engine==='fusion'){
        const diff=(r.baseLabels||[]).flatMap((v,j)=>v===r.labels[j]?[]:[r.aspects[j]+' · '+v+' → '+r.labels[j]]);
        box.append(textEl('small',(r.method||'specialist')+' · Δ v2.2 = '+diff.length));
        for(const line of diff)box.append(textEl('div',line));
      }
      details.push(box);
    }
    const chart=document.createElement('div');
    donut(chart,[[names[3],counts[3]],[names[1],counts[1]],[names[2],counts[2]]],'lượt đề cập');
    $('result').append(chart,...details);$('status').textContent=(modelName(engine)+' · '+version.slice(0,12))+' · '+views.length+' bình luận. Độ tin cậy là điểm mô hình chưa hiệu chuẩn.';
  }catch(e){$('status').textContent=e.message;}finally{$('run').disabled=false;}
}
const viAspect = {BATTERY:'Pin',CAMERA:'Camera',DESIGN:'Thiết kế',FEATURES:'Tính năng',GENERAL:'Nhận xét chung',PERFORMANCE:'Hiệu năng',PRICE:'Giá bán',SCREEN:'Màn hình','SER&ACC':'Dịch vụ & phụ kiện',STORAGE:'Bộ nhớ'};
let rankingMode='all', showAll=false, countsByAspect=[];
function openEvidence(j, sentiment=-1){
  $('aspect').value=String(j);
  $('polarity').value=String(sentiment);
  $('filter').value='detected';
  $('search').value='';
  updateSummary();filterRows();
  $('explorer').scrollIntoView({block:'start'});
}
function ranked(mode){
  return countsByAspect.map((counts,j)=>({j,n:mode==='all'?counts[1]+counts[2]+counts[3]:counts[Number(mode)]}))
    .sort((a,b)=>b.n-a.n || a.j-b.j);
}
function drawRanking(){
  const rows=ranked(rankingMode), section=$('rank-list');
  section.dataset.mode=rankingMode;
  section.replaceChildren(...rows.slice(0,showAll?rows.length:4).map(({j,n})=>{
    const btn=document.createElement('button');btn.className='rank-row';
    const bar=document.createElement('span');bar.className='track';
    const fill=document.createElement('i');fill.style.width=(rows[0].n?100*n/rows[0].n:0)+'%';bar.append(fill);
    btn.append(textEl('span',viAspect[data.aspects[j]]),bar,textEl('b',fmt(n)));
    btn.onclick=()=>openEvidence(j,rankingMode==='all'?-1:Number(rankingMode));return btn;
  }));
  $('rank-more').textContent=showAll?'Thu gọn':'Xem cả '+rows.length+' khía cạnh';
  $('rank-more').setAttribute('aria-expanded',String(showAll));
}
function setupMarketing(){
  countsByAspect=data.aspects.map(()=>[0,0,0,0]);
  data.reviews.forEach(r=>r.pred.forEach((v,j)=>{countsByAspect[j][v]++;}));
  const insightLines=renderInsights();
  const all=ranked('all'), top=all[0], total=all.reduce((n,row)=>n+row.n,0);
  $('spot-name').textContent=total?viAspect[data.aspects[top.j]]:'Chưa có lượt đề cập';
  $('spot-total').textContent=fmt(top.n)+' lượt · '+(total?pct(top.n/total):'—')+' tổng lượt đề cập';
  $('spot-open').disabled=!total;
  $('spot-open').onclick=()=>openEvidence(top.j);
  $('k-reviews').textContent=fmt(data.reviews.length);$('k-total').textContent=fmt(total);
  $('k-pos').textContent=fmt(countsByAspect.reduce((n,c)=>n+c[3],0));
  for(const button of document.querySelectorAll('[data-rank]')){
    button.onclick=()=>{
      rankingMode=button.dataset.rank;
      document.querySelectorAll('[data-rank]').forEach(b=>b.setAttribute('aria-pressed',String(b===button)));
      drawRanking();
    };
  }
  $('rank-more').onclick=()=>{showAll=!showAll;drawRanking();};
  $('brief').onclick=()=>{
    const lines=['ReviewLens | Tóm tắt phản hồi về điện thoại','Nguồn: '+(uploaded?uploaded.name+' · '+uploaded.model+' · '+uploaded.version:devData.model+' · UIT-ViSFD Dev'),
      fmt(data.reviews.length)+' bình luận · '+fmt(total)+' lượt đề cập',uploaded?'Phạm vi: '+[$('product').value||'Mọi sản phẩm',$('channel').value||'Mọi kênh',$('from-date').value||'Từ đầu',$('to-date').value||'Đến cuối'].join(' / '):'Dev Joint Macro-F1: '+pct(data.metrics.joint_macro_f1_30,2),'',
      'Khía cạnh | Tích cực | Tiêu cực | Trung tính | Tổng'];
    lines.splice(lines.length-1,0,...insightLines,'');
    all.forEach(({j,n})=>{const c=countsByAspect[j];lines.push([viAspect[data.aspects[j]],c[3],c[1],c[2],n].join(' | '));});
    lines.push('','Một bình luận có thể nhắc nhiều khía cạnh. Số lượt phản ánh lô đang xem và có thể chứa dự đoán sai.');
    if(ReviewLocale.english){
      const tr=ReviewLocale.translate;
      const source=uploaded?uploaded.name+' · '+uploaded.model+' · '+uploaded.version:devData.model+' · UIT-ViSFD Dev';
      const scope=uploaded?'Filters: '+[$('product').value||'All products',$('channel').value||'All channels',$('from-date').value||'Start',$('to-date').value||'End'].join(' / '):'Dev Joint Macro-F1: '+tr(pct(data.metrics.joint_macro_f1_30,2));
      lines.length=0;
      lines.push('ReviewLens | Smartphone customer feedback','Source: '+source,data.reviews.length.toLocaleString('en-US')+' reviews · '+total.toLocaleString('en-US')+' mentions',scope,'');
      for (const card of $('insight-cards').children) lines.push([...card.querySelectorAll('h3,strong,p')].map(el=>el.textContent).join(' — '));
      lines.push('','Aspect | Positive | Negative | Neutral | Total');
      all.forEach(({j,n})=>{const c=countsByAspect[j];lines.push([tr(viAspect[data.aspects[j]]),c[3],c[1],c[2],n].join(' | '));});
      lines.push('','Each review can mention multiple aspects. Counts cover the selected batch and may include prediction errors.');
    }
    const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([lines.join('\n')],{type:'text/plain;charset=utf-8'}));
    a.download=ReviewLocale.english?'ReviewLens-marketing-report.txt':'ReviewLens-tom-tat-marketing.txt';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  };
  drawRanking();
}

async function init(){
  $('run').onclick=analyze;
  const [web,original]=await Promise.all(['dev-web','dev'].map(async name=>{
    const res=await fetch('./assets/'+name+'.json');
    if(!res.ok)throw Error('Không tải được dữ liệu Dev.');
    return res.json();
  }));
  original.model='BamiBERT v1';web.model='BamiBERT Specialist';
  data=web;
  $('dev-source').onchange=()=>{
    devData=$('dev-source').value==='web'?web:original;
    resetTable();filterBatch();
    $('batch-status').textContent='Đang xem dữ liệu Dev của '+devData.model+'.';
  };
  $('metric').textContent=pct(data.metrics.joint_macro_f1_30,2);
  data.aspects.forEach((name,j)=>$('aspect').add(new Option(viAspect[name],j)));
  initBatch();setupMarketing();$('polarity').onchange=filterRows;
  $('aspect').onchange=()=>{updateSummary();filterRows();};$('search').oninput=filterRows;$('filter').onchange=filterRows;
  $('prev').onclick=()=>{page--;drawRows();};$('next').onclick=()=>{page++;drawRows();};$('export').onclick=exportRows;
  updateSummary();filterRows();
}
init().catch(e=>{$('range').textContent=e.message;});


const motionToggle = $('motion-toggle');
motionToggle.onclick = () => {
  const paused = $('overview').classList.toggle('paused');
  motionToggle.setAttribute('aria-pressed', String(paused));
  motionToggle.setAttribute('aria-label', paused ? 'Tiếp tục nền chuyển động' : 'Tạm dừng nền chuyển động');
  motionToggle.textContent = paused ? '▷' : 'Ⅱ';
};
