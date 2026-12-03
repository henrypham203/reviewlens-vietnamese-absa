'use strict';

function renderInsights() {
  const source = uploaded ? uploaded.name : 'UIT-ViSFD Dev';
  $('insight-scope').textContent = source + ' · ' + fmt(data.reviews.length) +
    ' bình luận · ' + (uploaded ? uploaded.model : devData.model);
  const lines = [];
  const cards = [
    {label: 'Điểm mạnh để truyền thông', polarity: 3, action: 'Đọc lời khen để chọn lợi ích sản phẩm cho thông điệp bán hàng.'},
    {label: 'Vấn đề cần xác minh', polarity: 1, action: 'Đọc phản ánh để xác định tình huống cần kiểm tra cùng nhóm sản phẩm.'}
  ].map(({label, polarity, action}) => {
    const card = document.createElement('article');
    card.append(textEl('h3', label));
    const candidates = ranked(String(polarity)).filter(({j,n}) => n > 0 && data.aspects[j] !== 'GENERAL');
    if (!candidates.length) {
      const empty = 'Chưa có lượt ' + names[polarity].toLowerCase() + ' về khía cạnh cụ thể.';
      card.append(textEl('p', empty));
      lines.push(label + ' — ' + empty);
      return card;
    }
    const {j,n} = candidates[0];
    const aspect = viAspect[data.aspects[j]];
    const counts = countsByAspect[j];
    const mentions = counts[1] + counts[2] + counts[3];
    const detail = fmt(n) + ' / ' + fmt(mentions) + ' lượt nhắc đến ' + aspect.toLowerCase() +
      ' mang sắc thái ' + names[polarity].toLowerCase() + ' (' + pct(n/mentions) + ').';
    card.append(textEl('strong', aspect), textEl('p', detail), textEl('p', action));
    const button = textEl('button', polarity === 3 ? 'Đọc lời khen' : 'Đọc phàn nàn');
    button.className = 'btn btn-outline-dark';
    button.onclick = () => openEvidence(j, polarity);
    card.append(button);
    lines.push(label + ' — ' + detail + ' ' + action);
    return card;
  });
  $('insight-cards').replaceChildren(...cards);
  return lines;
}
