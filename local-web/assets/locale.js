/* Interface localization. Vietnamese reviews, filenames, IDs and imported metadata stay verbatim. */
const ReviewLocale = (() => {
  const english = {
  "BamiBERT · bản câu ngắn":"BamiBERT · short-review edition",
  "Mẫu câu":"Phrase match",
  "Dữ liệu và kết quả câu ngắn":"Short-review data and results",
  "Mỗi dòng một bình luận. Bản mặc định nhận diện các mẫu câu ngắn đã gán nhãn và phân tích các câu còn lại bằng BamiBERT.":"One review per line. The default uses labeled short patterns and analyzes other reviews with BamiBERT.",
  "So sánh điện thoại":"Compare phones","So sánh điện thoại theo nhu cầu":"Compare phones by use case","Nguồn so sánh":"Comparison data","Nhu cầu":"Use case","Chơi game":"Gaming","Chụp ảnh":"Photography","Dùng cả ngày":"All-day use","Điện thoại A":"Phone A","Điện thoại B":"Phone B","Tải CSV so sánh":"Download comparison CSV","Nhập CSV có cột product":"Import a CSV with a product column","Bài dùng thử":"Usability exercise",
"BamiBERT · dữ liệu bổ sung (thử nghiệm)": "BamiBERT \u00b7 additional data (experimental)",
"Bản thử nghiệm học tiếp từ 320 bình luận điện thoại ngoài và 224 câu tổng hợp. Trên 1.112 bình luận Dev thật, bản này đạt 62,21% Joint Macro-F1; bản mặc định đạt 62,47%.": "The experimental model continued training on 320 external smartphone reviews and 224 synthetic examples. On 1,112 real Dev reviews it scored 62.21% Joint Macro-F1; the default model scored 62.47%.",
"Chi tiết thử nghiệm dữ liệu bổ sung": "Additional-data experiment details",
"BiLSTM dùng embedding fastText học trên tập Train. PhoBERT dùng kết quả lưu tại Checkpoint 3. BamiBERT và TF-IDF chạy trực tiếp trong trình duyệt.": "BiLSTM uses fastText embeddings learned on Train. PhoBERT scores come from Checkpoint 3. BamiBERT and TF-IDF run directly in the browser.",
"Báo cáo thực nghiệm và phân tích lỗi": "Experiment report and error analysis",
"Mô hình": "Model",
  "Giao diện": "Appearance",
  "Sáng": "Light",
  "Tối": "Dark",
  "ReviewLens · Báo cáo phản hồi khách hàng": "ReviewLens · Customer feedback report",
  "Tổng quan": "Overview",
  "Góc nhìn marketing": "Marketing insights",
  "Bình luận": "Review",
  "Nhập CSV": "Import CSV",
  "Thử BamiBERT": "Try BamiBERT",
  "UIT-ViSFD　/　TẬP DEV": "UIT-ViSFD / DEV SET",
  "Khách hàng nói gì": "What do customers say",
  "về": "about",
  "điện thoại?": "smartphones?",
  "Khám phá những điểm được khen và những trải nghiệm gây thất vọng qua đánh giá của người dùng Việt.": "Explore what Vietnamese customers praise and what frustrates them in smartphone reviews.",
  "Đọc báo cáo": "Explore the report",
  "ĐƯỢC NHẮC ĐẾN NHIỀU NHẤT": "MOST MENTIONED",
  "Đọc bình luận": "Read reviews",
  "Tạm dừng nền chuyển động": "Pause background motion",
  "Tiếp tục nền chuyển động": "Resume background motion",
  "Bình luận được phân tích": "Reviews analyzed",
  "Lượt đề cập được phát hiện": "Aspect mentions detected",
  "Lượt đề cập tích cực": "Positive mentions",
  "Mỗi bình luận có thể nhắc nhiều khía cạnh. Các gợi ý phản ánh mẫu đang xem. Đọc bình luận gốc trước khi dùng trong thông điệp bán hàng.": "One review can mention several aspects. These findings describe the current sample. Check the original reviews before using them in marketing copy.",
  "Khách đang chú ý điều gì?": "What are customers talking about?",
  "So sánh số lượt đề cập do mô hình dự đoán. Chọn một hàng để đọc bình luận tương ứng.": "Compare the mentions detected by the model. Select a row to read the corresponding reviews.",
  "Tải báo cáo TXT": "Download TXT report",
  "Xếp hạng theo": "Rank by",
  "Được nhắc nhiều": "Most mentioned",
  "Được khen nhiều": "Most praised",
  "Bị phàn nàn nhiều": "Most complaints",
  "Xem cả 10 khía cạnh": "Show all 10 aspects",
  "Thu gọn": "Show fewer",
  "Cảm xúc và lỗi dự đoán": "Sentiment and prediction errors",
  "Mỗi lượt là một khía cạnh được mô hình phát hiện trong một bình luận.": "Each mention is one aspect detected in one review.",
  "Khía cạnh": "Aspect",
  "Tất cả khía cạnh": "All aspects",
  "Sắc thái cảm xúc": "Sentiment breakdown",
  "Nguyên nhân sai": "Error types",
  "Bình luận và nhãn đối chiếu": "Reviews and reference labels",
  "Xem từng quyết định và độ tin cậy của mô hình. Với CSV riêng, chọn nhãn đối chiếu để ghi nhận kết quả kiểm tra.": "Inspect each prediction and its confidence. For your own CSV, select a reference label to record your assessment.",
  "Xuất kết quả CSV": "Export results as CSV",
  "Tải nhãn đã kiểm tra": "Export verified labels",
  "Lọc theo dự đoán": "Filter by prediction",
  "Mọi sắc thái": "All sentiments",
  "Tích cực": "Positive",
  "Tiêu cực": "Negative",
  "Trung tính": "Neutral",
  "Không đề cập": "Not mentioned",
  "Tìm bình luận": "Search reviews",
  "Tìm nội dung hoặc mã bình luận…": "Search by review text or ID…",
  "Lọc kết quả": "Filter results",
  "Có nhãn thật hoặc dự đoán": "Reference or predicted mentions",
  "Có khía cạnh được dự đoán": "Predicted mentions",
  "Chỉ dự đoán sai": "Errors only",
  "Tất cả, gồm NONE": "All decisions, including NONE",
  "Nhãn thật": "Reference label",
  "Dự đoán": "Prediction",
  "Độ tin cậy": "Confidence",
  "Trước": "Previous",
  "Sau": "Next",
  "Dữ liệu phân tích": "Review dataset",
  "Nạp CSV UTF-8 có cột review. Có thể thêm review_id, product, date (YYYY-MM-DD) và channel. Mỗi lô tối đa 300 bình luận.": "Upload a UTF-8 CSV with a review column containing Vietnamese text. Optional columns are review_id, product, date (YYYY-MM-DD) and channel. Each batch supports up to 300 reviews.",
  "Tải CSV mẫu": "Download sample CSV",
  "Kết quả đối chiếu trên Dev": "Dev prediction source",
  "BamiBERT v1 · dự đoán đã lưu": "BamiBERT v1 · archived predictions",
  "Chọn tệp CSV": "Choose CSV file",
  "Mô hình phân tích": "Analysis model",
  "BamiBERT Specialist · trong trình duyệt": "BamiBERT Specialist · in browser",
  "TF-IDF Logistic · trong trình duyệt": "TF-IDF Logistic · in browser",
  "Phân tích CSV": "Analyze CSV",
  "Chạy 3 bình luận mẫu": "Run 3 sample reviews",
  "Đóng lô và về Dev": "Close batch and return to Dev",
  "Sản phẩm": "Product",
  "Kênh": "Channel",
  "Từ ngày": "From date",
  "Đến ngày": "To date",
  "Thử bình luận mới": "Analyze new reviews",
  "Mỗi dòng một bình luận. BamiBERT Specialist tải trọng số ở lượt đầu và xử lý ngay trên thiết bị.": "Enter one Vietnamese review per line. On first use, BamiBERT Specialist downloads its weights and analyzes the text on your device.",
  "Mô hình": "Model",
  "Bình luận cần phân tích": "Vietnamese reviews to analyze",
  "Phân tích": "Analyze",
  "BamiBERT được đánh giá như thế nào?": "How was BamiBERT evaluated?",
  "Nhóm 9 huấn luyện trên 7.786 bình luận UIT-ViSFD và chọn checkpoint bằng tập Dev. Với mỗi khía cạnh, mô hình chọn một trong bốn nhãn: tích cực, trung tính, tiêu cực hoặc không đề cập.": "Group 9 trained on 7,786 UIT-ViSFD reviews and selected the checkpoint on the Dev set. For each aspect, the model predicts positive, neutral, negative or not mentioned.",
  "Joint Macro-F1 trung bình trên 30 cặp khía cạnh và cảm xúc. Nhãn không đề cập được loại khỏi trung bình.": "Joint Macro-F1 averages F1 across 30 aspect–sentiment pairs. The average excludes the not-mentioned label.",
  "Tập đánh giá": "Evaluation set",
  "Bản web trước": "Previous web model",
  "BamiBERT hiện tại": "Current BamiBERT",
  "Điểm trên được đo bằng bộ mô hình chạy trong trình duyệt. Ví dụ, trên Dev, F1 cho pin tích cực là 92,0% và pin trung tính là 49,5%. Các nhận xét trung tính về pin cần được đọc lại kỹ hơn.": "Scores were measured with the browser model. On Dev, positive battery mentions scored 92.0% F1, compared with 49.5% for neutral battery mentions. Review neutral battery predictions more closely.",
  "Chi tiết 30 nhãn Dev": "Dev results for all 30 labels",
  "Chi tiết 30 nhãn Test": "Test results for all 30 labels",
  "ReviewLens · UIT-ViSFD   /   Nhóm 9 ·": "ReviewLens · UIT-ViSFD / Group 9 ·",
  "Phương pháp và kết quả": "Method and results",
  "Điểm mạnh để truyền thông": "Strength to highlight",
  "Vấn đề cần xác minh": "Issue to investigate",
  "Đọc lời khen để chọn lợi ích sản phẩm cho thông điệp bán hàng.": "Read the praise to identify a product benefit to highlight.",
  "Đọc phản ánh để xác định tình huống cần kiểm tra cùng nhóm sản phẩm.": "Read the complaints to identify situations to investigate with the product team.",
  "Đọc lời khen": "Read praise",
  "Đọc phàn nàn": "Read complaints",
  "Pin": "Battery",
  "Thiết kế": "Design",
  "Tính năng": "Features",
  "Nhận xét chung": "Overall experience",
  "Hiệu năng": "Performance",
  "Giá bán": "Price",
  "Màn hình": "Screen",
  "Dịch vụ & phụ kiện": "Service & accessories",
  "Bộ nhớ": "Storage",
  "lượt đề cập": "mentions",
  "lỗi": "errors",
  "Dự đoán thừa": "False positives",
  "Bỏ sót": "Missed mentions",
  "Sai cảm xúc": "Wrong sentiment",
  "Chưa có nhãn đối chiếu cho phạm vi này.": "No reference labels are available for this selection.",
  "Không có kết quả phù hợp.": "No matching results.",
  "Nhập 1–32 dòng, mỗi dòng tối đa 10.000 ký tự.": "Enter 1–32 lines with up to 10,000 characters each.",
  "Đang phân tích…": "Analyzing…",
  "Chưa phát hiện khía cạnh nào.": "No aspects detected.",
  "Chưa có lượt đề cập": "No mentions yet",
  "Không tải được dữ liệu Dev.": "Could not load the Dev dataset.",
  "Chưa kiểm tra": "Unverified",
  "Tất cả": "All",
  "Quyết định đã kiểm tra": "Verified decisions",
  "Khoảng ngày không hợp lệ.": "Invalid date range.",
  "Chọn tệp CSV trước.": "Choose a CSV file first.",
  "Tệp vượt 5 MB.": "The file exceeds 5 MB.",
  "Cần cột review và tên cột duy nhất.": "Include a review column and use unique column names.",
  "Cần 1–300 dòng dữ liệu.": "Include between 1 and 300 data rows.",
  "Phiên bản mô hình thay đổi giữa lô.": "The model version changed during the batch.",
  "Thứ tự kết quả không khớp.": "The result order does not match the input.",
  "Sai sơ đồ nhãn.": "The label schema does not match.",
  "Không tải được CSV mẫu.": "Could not load the sample CSV.",
  "CSV có dấu ngoặc kép chưa đóng.": "The CSV contains an unclosed quotation mark.",
  "Thay lô sẽ xóa nhãn kiểm tra chưa tải xuống. Tiếp tục?": "Replacing this batch will discard unexported labels. Continue?",
  "Đóng lô và xóa nhãn kiểm tra trong phiên này?": "Close the batch and discard this session’s verified labels?",
  "Không tải được mô hình CPU.": "Could not load the CPU model.",
  "Mỗi bình luận cần 1–10.000 ký tự.": "Each review must contain 1–10,000 characters.",
  "Tệp mô hình tải chưa đầy đủ. Hãy tải lại trang.": "Model files are incomplete. Reload the page and try again.",
  "Đang khởi tạo BamiBERT…": "Initializing BamiBERT…",
  "Không khởi động được BamiBERT. Hãy tải lại trang và thử bằng trình duyệt mới.": "Could not start BamiBERT. Reload the page or try a recent browser.",
  "Một bình luận có thể nhắc nhiều khía cạnh. Số lượt phản ánh lô đang xem và có thể chứa dự đoán sai.": "Each review can mention multiple aspects. Counts cover the selected batch and may include prediction errors.",
  "Ngôn ngữ": "Language",
  "Tiếng Việt": "Tiếng Việt"
};
  const norm = s => s.replace(/\s+/gu, ' ').trim();
  const labels = new Map(Object.entries(english).map(([key,value]) => [norm(key),value]));
  const aspects = new Map(['Pin','Camera','Thiết kế','Tính năng','Nhận xét chung','Hiệu năng','Giá bán','Màn hình','Dịch vụ & phụ kiện','Bộ nhớ'].map(a=>[a.toLowerCase(),english[a]||a]));
  const sentiments = { 'tích cực':'positive', 'tiêu cực':'negative', 'trung tính':'neutral' };
  let language = 'vi';
  try { if (localStorage.getItem('reviewlens-language') === 'en') language = 'en'; } catch {}
  const originals = new WeakMap(), attrs = new WeakMap();
  function numeric(s) {
    return s.replace(/\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+/g, n =>
      Number(n.replaceAll('.','').replace(',','.')).toLocaleString('en-US',{minimumFractionDigits:n.includes(',')?n.split(',')[1].length:0}));
  }
  function translate(raw) {
    if(language !== 'en' || typeof raw !== 'string') return raw;
    const s=raw.trim(), exact=labels.get(norm(s));
    if(exact) return raw.replace(s,()=>exact);
    if(!s) return raw;
    const rules = [
      [/^(.+) lượt nhắc đến (.+) mang sắc thái (.+) \((.+)\)\.$/, (_,counts,a,p,rate)=>numeric(counts)+' mentions of '+(aspects.get(a)||a).toLowerCase()+' were '+sentiments[p]+' ('+numeric(rate)+').'],
      [/^Chưa có lượt (.+) về khía cạnh cụ thể\.$/,(_,p)=>'No '+sentiments[p]+' mentions of a specific aspect.'],
      [/^(.+) lượt · (.+) tổng lượt đề cập$/,(_,n,p)=>numeric(n)+' mentions · '+numeric(p)+' of all mentions'],
      [/^(.+) bình luận\. Độ tin cậy là điểm mô hình chưa hiệu chuẩn\.$/,(_,s)=>s+' reviews. Confidence is an uncalibrated model score.'],
      [/^(.+) bình luận · (.+)$/,(_,left,right)=>left.replace(/([\d.]+)(\s*)$/,(_,n,space)=>numeric(n)+space)+' reviews · '+right],
      [/^(.+) quyết định$/,(_,s)=>numeric(s)+' decisions'],
      [/^Đang xem dữ liệu Dev của (.+)\.$/,(_,s)=>'Showing Dev predictions from '+s+'.'],
      [/^Đã nạp (.+)\. Nhãn kiểm tra chỉ lưu trong phiên này; tải CSV trước khi đóng trang\.$/,(_,s)=>'Loaded '+s+'. Verified labels are saved for this session. Export before closing the page.'],
      [/^(.+ · )(Đang tải BamiBERT · .+|BamiBERT · bình luận .+)$/,(_,prefix,msg)=>prefix+translate(msg)],
      [/^Đang xử lý (.+)…$/,(_,n)=>'Processing '+n+'…'],
      [/^Đang tải BamiBERT · (.+)$/,(_,n)=>'Downloading BamiBERT · '+n],
      [/^BamiBERT · bình luận (.+)$/,(_,n)=>'BamiBERT · review '+n],
      [/^Không tải được thành phần mô hình (.+)\. Hãy thử lại\.$/,(_,s)=>'Could not load a model component '+s+'. Try again.'],
      [/^Nhãn kiểm tra (.+)$/,(_,s)=>'Verified label for '+s],
      [/^Dòng (\d+) lệch số cột\. Dùng ngoặc kép nếu review chứa dấu phẩy\.$/,(_,n)=>'Row '+n+' has the wrong number of columns. Quote reviews that contain commas.'],
      [/^ID trống, trùng hoặc quá dài ở dòng (\d+)$/,(_,n)=>'Missing, duplicate or overly long ID on row '+n],
      [/^Nội dung trống hoặc quá dài ở dòng (\d+)$/,(_,n)=>'Missing or overly long review on row '+n],
      [/^Ngày không hợp lệ ở dòng (\d+)$/,(_,n)=>'Invalid date on row '+n],
      [/^(.+) bình luận$/,(_,n)=>numeric(n)+' reviews'],
      [/^(.+) lượt đề cập$/,(_,n)=>numeric(n)+' mentions']
    ];
    for(const [pattern,render] of rules) if(pattern.test(s))return s.replace(pattern,render);
    if(s.includes(' · '))return s.split(' · ').map(translate).join(' · ');
    if(/^[\d.,% /–—]+$/.test(s))return numeric(s);
    return raw;
  }
  function localizeText(node){
    const parent=node.parentElement;
    if(!parent || parent.closest('script,style,textarea,#cmp-meta,#cmp-output,#cmp-proof,#cmp-left option,#cmp-right option,#cmp-source option,.chat-window,#rows td:first-child,#product option:not([value=""]),#channel option:not([value=""])'))return;
    if(parent.id==='source-title' && !node.data.includes('UIT-ViSFD'))return;
    const previous=originals.get(node), raw=previous && node.data===previous.shown?previous.raw:node.data;
    let shown=raw;
    if(parent.closest('#result summary')){if(language==='en')shown=raw.replace(/ · đã cắt bớt token$/,' · token limit reached');}
    else shown=translate(raw);
    if(shown!==node.data)node.data=shown;
    originals.set(node,{raw,shown});
  }
  function localizeAttrs(el){
    let values=attrs.get(el);
    for(const attr of ['aria-label','placeholder','title']){
      if(!el.hasAttribute(attr))continue;
      if(!values){values={};attrs.set(el,values);}
      const current=el.getAttribute(attr), prev=values[attr];
      const raw=prev && prev.shown===current?prev.raw:current, shown=translate(raw);
      if(shown!==current)el.setAttribute(attr,shown);
      values[attr]={raw,shown};
    }
  }
  function scan(root){
    if(root.nodeType===Node.TEXT_NODE){localizeText(root);return;}
    if(root.nodeType!==Node.ELEMENT_NODE)return;
    localizeAttrs(root);
    const walker=document.createTreeWalker(root,NodeFilter.SHOW_TEXT);
    while(walker.nextNode())localizeText(walker.currentNode);
    root.querySelectorAll('[aria-label],[placeholder],[title]').forEach(localizeAttrs);
  }
  function select(lang){
    language=lang;
    document.documentElement.lang=lang;
    try{localStorage.setItem('reviewlens-language',lang);}catch{}
    document.getElementById('lang-vi').setAttribute('aria-pressed',String(lang==='vi'));
    document.getElementById('lang-en').setAttribute('aria-pressed',String(lang==='en'));
    scan(document.documentElement);
  }
  for(const lang of ['vi','en'])document.getElementById('lang-'+lang).onclick=()=>select(lang);
  select(language);
  new MutationObserver(records=>{
    for(const r of records){
      if(r.type==='attributes')localizeAttrs(r.target);
      else if(r.type==='characterData')localizeText(r.target);
      else r.addedNodes.forEach(scan);
    }
  }).observe(document.documentElement,{subtree:true,childList:true,characterData:true,attributes:true,attributeFilter:['aria-label','placeholder','title']});
  return {translate,get english(){return language==='en';},originalText(el){const record=originals.get(el.firstChild);return record?.raw??el.textContent;}};
})();
