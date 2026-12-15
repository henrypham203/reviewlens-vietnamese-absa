'use strict';
const ReviewLensBami = (() => {
  let worker, nextId=0;
  const pending=new Map();
  function connect() {
    if (worker) return;
    worker=new Worker('./assets/bami/fusion-worker.mjs?v=85e3e15bfb56',{type:'module'});
    worker.onmessage=({data})=>{
      const job=pending.get(data.id);
      if (!job) return;
      if(data.message) { job.progress(data.message); return; }
      pending.delete(data.id);
      if(data.error) job.reject(Error(data.error));
      else job.resolve(data);
    };
    worker.onerror=()=>{
      worker.terminate();worker=null;
      for(const job of pending.values()) job.reject(Error('Không khởi động được BamiBERT. Hãy tải lại trang và thử bằng trình duyệt mới.'));
      pending.clear();
    };
  }
  function batch(reviews,progress=()=>{},variant) {
    connect();
    const id=++nextId;
    return new Promise((resolve,reject)=>{
      pending.set(id,{resolve,reject,progress});
      worker.postMessage({id,reviews,variant});
    });
  }
  return {batch};
})();
