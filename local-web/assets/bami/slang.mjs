// Vietnamese smartphone reviews: accept a clause only if its entire opinion resolves.
const fold = s => s.toLowerCase().normalize('NFD').replace(/\p{M}/gu, '').replaceAll('đ', 'd');
const words = s => s.split('|').map(fold);
const reactions = words('vcl|vkl|vl|vcc|vcđ|vãi|vãi cả lồn|vãi lồn|vãi chưởng|vãi đạn|vãi ò|vãi chày|vãi nồi|vch|vãi cả chưởng|vler|vchưởng|vờ lờ|đm|đmm|đcm|đmẹ|đù|đậu má|đệt|wtf|omg|clm');
const emphasis = [...reactions, ...words('phết|phết đấy|kinh khủng|kinh|ghê|ghê luôn|thật sự|thiệt sự|luôn á|luôn|lắm|quá trời|quá|cực|dã man|hết nước chấm|xỉu|xỉu luôn')].sort((a,b)=>b.length-a.length);
const groups = [
 ['BATTERY','thời lượng pin|quả pin|cục pin|pin|pjn','trâu|trâu bò|lì đòn|xài mãi không hết|bao trâu|khỏe re','tụt như tụt quần|tụt như nước|tụt sml|tụt sấp mặt|tụt không phanh|hút máu|hao như nước|xài cái vèo đã hết|yếu sinh lý|hẻo|đuối|hẻo quá'],
 ['CAMERA','camera trước|camera sau|cam trước|cam sau|chụp hình|chụp ảnh|chụp hình ban đêm|cam selfie|chụp đêm|máy ảnh|camera|selfie|quay phim|quay video|chụp|cam','ảo diệu|nét căng|nét lẹt|ảo lòi|nét|đẹp|bao nét|ngon nghẻ|xịn sò','bệt hết|bệt|nát bét|nhoè nhoẹt|mờ tịt|mờ căm|nát|xấu|mờ|như khoai tây'],
 ['DESIGN','ngoại hình|thiết kế|kiểu dáng|mặt lưng|form máy|nhìn ngoài','xinh phết|xinh|sang xịn mịn|bén|đẹp mê|đẹp','phèn|quê một cục|phèn chúa|thô kệch|xấu đau xấu đớn|xấu'],
 ['FEATURES','mở khoá tay|mở khóa tay|vân tay|wifi|wi-fi|bluetooth|sóng|face id','bắt ngon|ngon lành|nhạy bén|nhạy|căng đét','tịt ngòi|chập chờn|phế|mãi mới ăn|tịt'],
 ['GENERAL','chiếc điện thoại|con điện thoại|điện thoại|smartphone|đth|con máy|em máy|sản phẩm|máy này|đt|đthoại|máy','ưng cái bụng|đáng đồng tiền|ngon bổ rẻ|đỉnh của chóp|đáng tiền|đáng mua','tiền mất tật mang|phí tiền|rác phẩm|củ chuối|chán đời'],
 ['PERFORMANCE','hiệu năng|chơi game|chiến game|máy chạy|điện thoại chạy|lướt|chip|fps','cân tất|ngon ơ|mướt|mượt như bơ|mượt mà|mượt|bao mượt|chiến ngon','giật tung chảo|lag tung chảo|giật banh xác|lag sml|drop fps|tụt fps|lag lòi|lag|giật|khựng|tí là khựng|đơ như cây cơ'],
 ['PRICE','mức giá|giá bán|giá máy|giá|mức này','hạt dẻ|ngon bổ rẻ|rẻ bèo|rẻ hú hồn|hời|mềm xèo','chát|chát chúa|cắt cổ|đau ví|chua|trên trời|hút máu'],
 ['SCREEN','màn hình|màn hiển thị|màn','đã mắt|nịnh mắt|nét căng|mướt mắt|nét|đẹp','rỗ banh|tối thui|ám lè|bệt màu|mù mắt|rỗ'],
 ['SER&ACC','nhân viên tư vấn|nhân viên|dịch vụ|shop|tư vấn|bảo hành|phụ kiện|cáp sạc','có tâm|cưng xỉu|dễ thương|dễ cưng|nhiệt tình','vô tâm|chán đời|lươn lẹo|láo|hách dịch|như đuổi khách'],
 ['STORAGE','bộ nhớ trong|bộ nhớ|dung lượng lưu trữ|dung lượng','bao la|tha hồ lưu|dư xăng|rộng thênh thang','bé tí|hẻo|lẹt đẹt|thiếu trước hụt sau|đầy cái vèo|nhỏ giọt']
];
const generic = new Map();
function register(map, list, label){for(const s of words(list))map.set(s,label);}
register(generic,'ngon|ngon nghẻ|ngon lành|xịn|xịn sò|xịn xò|đỉnh|đỉnh chóp|đỉnh của chóp|bá cháy|hết nước chấm|okela|ô kê|oke|ok|ổn áp|đỉnh kout|đỉnh nóc kịch trần|đỉnh nóc|mlem|cháy phố|bá đạo|bá cháy bọ chét|uy tín|xịn mịn|vip pro|vippro|vjp|okie|xuất sắc|ưng|tốt','Positive');
register(generic,'như lồn|như l|như cái lồn|như lol|như loz|như lz|như cc|như cặc|như cứt|như qq|như quần què|như cái quần què|như lolz|như lozz|như lone|như cái đb|như đb|như buồi|như đầu buồi|như shjt|như shit|rác|phế|cùi|cùi bắp|cùi mía|cùi bép|phèn ỉa|như hạch|như quỷ|như trò đùa|dỏm|lởm|chán òm|tệ|tồi|dở|toang|nát|chán|khắm','Negative');
register(generic,'tàm tạm|tàng tàng|bình bình|cũng thường|bình thường|tạm được|tạm','Neutral');
const subjects=[];
for(const [aspect,names,pos,neg] of groups){
  const opinions=new Map(generic);
  register(opinions,pos,'Positive');register(opinions,neg,'Negative');
  for(const name of words(names))subjects.push({name,aspect,opinions});
}
subjects.sort((a,b)=>b.name.length-a.name.length);
function classify(p, opinions){
  const prefix=/^(?:nay |cua may |cua dien thoai )?(?:(?:cung|thi|rat|hoi|sieu|bao|qua|cuc ky|dung la|dung kieu) )*/u;
  p=p.replace(prefix,'');
  for(let n=0;n<4;n++){
    if(opinions.has(p))return opinions.get(p);
    const negative=p.match(/^(?:khong|ko|khum|hong|hok|hem|khong he|k|deo|dell|dich) (.+)$/u);
    if(negative && opinions.has(negative[1])){
      const prior=opinions.get(negative[1]);
      if(prior==='Positive')return 'Negative';
      if(prior==='Negative')return 'Positive';
    }
    const suffix=emphasis.find(x=>p.endsWith(' '+x));
    if(!suffix)break;
    p=p.slice(0,-suffix.length-1);
  }
  return null;
}
export function slangLabels(review, aspects, ordinaryClause){
  const text=fold(review.trim()).replace(/[.!！]+$/u,'').replace(/\s+/gu,' ').trim();
  if(!text || text.split(' ').length>28 || /[?？]/u.test(text))return null;
  const out=aspects.map(()=>'NONE');
  if(reactions.includes(text))return out;
  // A complete product verdict can omit its subject in a review.
  // Only match the whole review here: a bare second clause may refer to a named aspect.
  const overall = classify(text, subjects.find(item=>item.aspect==='GENERAL').opinions);
  if(overall){
    out[aspects.indexOf('GENERAL')]=overall;
    return out;
  }
  function clause(raw){
    const s=raw.replace(/^(?:(?:dm|dcm|clm|du|vai|tui thay|minh thay|toi thay|con) )+/u,'');
    for(const {name,aspect,opinions} of subjects){
      if(!s.startsWith(name+' '))continue;
      const p=s.slice(name.length+1);
      // A phone-level clause can describe its looks, speed or camera.
      if(aspect==='GENERAL'){
        const next=p.replace(/^nay /u,'');
        for(const [pattern,target] of [[/^(?:chup|camera|cam) /u,'CAMERA'],[/^(?:choi game|chay) /u,'PERFORMANCE']]){
          if(pattern.test(next)){
            const y=classify(next.replace(pattern,''),subjects.find(x=>x.aspect===target).opinions);
            if(y)return [target,y];
          }
        }
        for(const target of ['DESIGN','PERFORMANCE']){
          const choices=subjects.find(x=>x.aspect===target).opinions;
          const specific=new Map([...choices].filter(([k])=>!generic.has(k)));
          const y=classify(next,specific); if(y)return [target,y];
        }
      }
      const y=classify(p,opinions);if(y)return [aspect,y];
    }
    // Preserve v2.0 handling for ordinary clauses, including “pin yếu vl”.
    for(const candidate of [s,...emphasis.filter(x=>s.endsWith(' '+x)).map(x=>s.slice(0,-x.length-1))]){
      const v=ordinaryClause(candidate);
      if(v && v.filter(x=>x!=='NONE').length===1){const i=v.findIndex(x=>x!=='NONE');return [aspects[i],v[i]];}
    }
    return null;
  }
  function consume(segment){
    const hit=clause(segment);
    if(hit){
      const [a,y]=hit,i=aspects.indexOf(a);
      if(out[i]!=='NONE' && out[i]!==y)return false;
      out[i]=y;return true;
    }
    // Separating only after matching the complete clause preserves “mượt mà”.
    for(const separator of [' nhung ',' ma ',' va ',' con ']){
      const i=segment.indexOf(separator);
      if(i>0)return consume(segment.slice(0,i)) && consume(segment.slice(i+separator.length));
    }
    return false;
  }
  for(const part of text.split(/\s*[,;]\s*(?:(?:nhung|ma|va|con) )?/u)){
    if(!part || !consume(part))return null;
  }
  return out;
}
