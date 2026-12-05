// Match complete, explicit statements. Unrecognized clauses go to the original model.
const labels = ['NONE', 'Negative', 'Neutral', 'Positive'];
const aliases = new Map([['ko', 'không'], ['k', 'không'], ['hok', 'không'], ['kh', 'không'], ['dt', 'đt']]);

// Only accept unaccented spellings that resolve to one aspect/polarity pair.
const asciiCache = new WeakMap();
function fold(s) { return s.normalize('NFD').replace(/\p{M}/gu,'').replaceAll('đ','d'); }
function asciiLexicon(lexicon) {
  if (asciiCache.has(lexicon)) return asciiCache.get(lexicon);
  const subjects=Object.create(null), tables=[];
  for(const [subject,id] of Object.entries(lexicon.subjects)) {
    const key=fold(subject);
    if(!Object.hasOwn(subjects,key)) { subjects[key]=tables.length; tables.push(Object.create(null)); }
    const table=tables[subjects[key]];
    for(const [phrase,label] of Object.entries(lexicon.tables[id])) {
      const p=fold(phrase);
      if(!Object.hasOwn(table,p)) table[p]=label;
      else if(String(table[p])!==String(label)) table[p]=null;
    }
  }
  const value={subjects,tables}; asciiCache.set(lexicon,value); return value;
}

function matchClause(text, lexicon, ascii=false) {
  const words = text.split(' ');
  for (let end = Math.min(words.length - 1, 4); end > 0; end--) {
    const subject = words.slice(0, end).join(' ');
    if (!Object.hasOwn(lexicon.subjects, subject)) continue;
    const table = lexicon.tables[lexicon.subjects[subject]];
    const phrase = words.slice(end).join(' ').replace(/^(?:này|của máy|của điện thoại) /u, '');
    const canonical = ascii ? phrase.replace(/^(?:nay|cua may|cua dien thoai) /u,'') : phrase;
    const simplified = canonical.replace(/^(?:rất|hơi|khá|quá|siêu|cực kỳ|thật sự) /u, '')
                             .replace(/ (?:lắm|quá|thật|thiệt|luôn|ghê)$/u, '');
    const bare = ascii ? canonical.replace(/^(?:rat|hoi|kha|qua|sieu|cuc ky|that su) /u,'').replace(/ (?:lam|qua|that|thiet|luon|ghe)$/u,'') : simplified;
    for (const key of [phrase, canonical, bare]) {
      if (Object.hasOwn(table, key)) return table[key];
    }
  }
  return null;
}

export function shortLabels(review, lexicon, aspects) {
  let text = review.normalize('NFC').toLowerCase().trim();
  if (!text || text.split(/\s+/u).length > 12 || /[?？]/u.test(text)) return null;
  text = text.replace(/[.!！。]+$/u, '').trim().split(/\s+/u).map(w => aliases.get(w) ?? w).join(' ');
  const ascii = /^[\x20-\x7e]+$/.test(review.trim());
  if (ascii) { text=fold(text); lexicon=asciiLexicon(lexicon); }
  const single = matchClause(text, lexicon, ascii);
  if (single) {
    const result = aspects.map(() => 'NONE');
    result[single[0]] = labels[single[1]];
    return result;
  }
  const separator = ascii ? /\s*[,;]\s*(?:(?:nhung|va|ma)\s+)?|\s+(?:nhung|va)\s+/u
                          : /\s*[,;]\s*(?:(?:nhưng|và|mà)\s+)?|\s+(?:nhưng|và)\s+/u;
  const result = aspects.map(() => 'NONE');
  for (const segment of text.split(separator)) {
    // "mà" also occurs inside predicates such as "mượt mà".
    const complete = matchClause(segment, lexicon, ascii);
    const matches = complete ? [complete] : segment.split(ascii ? / ma /u : / mà /u).map(c=>matchClause(c,lexicon,ascii));
    for (const match of matches) {
      if (!match) return null;
      const [index, value] = match;
      if (result[index] !== 'NONE' && result[index] !== labels[value]) return null;
      result[index] = labels[value];
    }
  }
  return result;
}

// For short paraphrases outside the dictionary, use the trained head only when
// it identifies one aspect strongly. Keep the original model on ambiguous rows.
export function shortHeadPrediction(hidden, head, aspects) {
  const probabilities=[];
  for (let a=0; a<aspects.length; a++) {
    const logits=[];
    for (let c=0; c<4; c++) {
      const i=4*a+c;
      let score=head.bias[i];
      const offset = 768*i;
      for(let k=0;k<768;k++) score+=hidden[k]*head.weightBytes[offset+k]*head.scale[i];
      logits.push(score);
    }
    const max=Math.max(...logits);
    const exp=logits.map(v=>Math.exp(v-max));
    const sum=exp.reduce((a,b)=>a+b,0);
    probabilities.push(exp.map(v=>v/sum));
  }
  const indices=probabilities.map(row=>row.indexOf(Math.max(...row)));
  if(indices.filter(i=>i!==0).length!==1) return null;
  if(!indices.every((c,j)=>probabilities[j][c]>=(c===0 ? .75 : .90))) return null;
  return {labels:indices.map(c=>labels[c]),probabilities};
}
