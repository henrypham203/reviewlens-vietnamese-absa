"""Train-only fastText skip-gram and a bidirectional LSTM for UIT-ViSFD."""
import argparse
import csv
import json
import re
import tempfile
import unicodedata
from functools import lru_cache
from pathlib import Path

import fasttext
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

ASPECTS = ['BATTERY','CAMERA','DESIGN','FEATURES','GENERAL','PERFORMANCE','PRICE','SCREEN','SER&ACC','STORAGE']
LABELS = ['NONE','Negative','Neutral','Positive']
DIM, HIDDEN, MAX_LEN, SEED = 64, 40, 128, 42


def tokens(text):
    text = unicodedata.normalize('NFC', text).lower()
    return re.findall(r'\w+|[^\w\s]', text) or ['<empty>']


def read_split(directory, split):
    with (directory / (split + '.csv')).open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    y = np.zeros((len(rows), len(ASPECTS)), dtype=np.int64)
    for i, row in enumerate(rows):
        for a, p in re.findall(r'\{([^{}#]+)#([^{}#]+)\}', row['label']):
            y[i, ASPECTS.index(a)] = LABELS.index(p)
    return [tokens(r['comment']) for r in rows], torch.from_numpy(y)


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.LSTM(DIM, HIDDEN, bidirectional=True, batch_first=True)
        self.out = nn.Sequential(nn.Dropout(0.2), nn.Linear(HIDDEN * 2, 40))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        encoded, _ = self.encoder(packed)
        hidden, _ = pad_packed_sequence(encoded, batch_first=True)
        valid = torch.arange(hidden.size(1))[None, :] < lengths[:, None]
        pooled = hidden.masked_fill(~valid.unsqueeze(-1), float('-inf')).amax(1)
        return self.out(pooled).reshape(-1, 10, 4)


def vectors(ft):
    @lru_cache(maxsize=50000)
    def vector(word):
        return ft.get_word_vector(word)
    def encode(words):
        return torch.from_numpy(np.stack([vector(w) for w in words[:MAX_LEN]]))
    return encode


def batch(items, indices):
    seq = [items[int(i)] for i in indices]
    return pad_sequence(seq, batch_first=True), torch.tensor([len(s) for s in seq])


@torch.inference_mode()
def predict(model, items):
    model.eval()
    return torch.cat([model(*batch(items, range(i, min(i+64, len(items))))).argmax(-1)
                      for i in range(0,len(items),64)]).numpy()


def report(y, p):
    pairs = []
    for j, aspect in enumerate(ASPECTS):
        for label in range(1,4):
            gold, pred = y[:,j] == label, p[:,j] == label
            tp = int((gold & pred).sum())
            support, predicted = int(gold.sum()), int(pred.sum())
            pairs.append(dict(aspect=aspect, polarity=LABELS[label], support=support,
                              tp=tp, fp=predicted-tp, fn=support-tp,
                              f1=2*tp/max(1,support+predicted)))
    return float(np.mean([r['f1'] for r in pairs])), pairs


def train(directory, output):
    output.mkdir(parents=True, exist_ok=True)
    train_words, y = read_split(directory,'Train')
    dev_words, dev_y = read_split(directory,'Dev')
    with tempfile.TemporaryDirectory() as tmp:
        corpus = Path(tmp)/'train.txt'
        corpus.write_text('\n'.join(' '.join(words) for words in train_words)+'\n',encoding='utf-8')
        ft = fasttext.train_unsupervised(str(corpus), model='skipgram', dim=DIM, epoch=10,
                ws=5, minn=3, maxn=6, bucket=24000, minCount=2, thread=1, verbose=0)
    ft.save_model(str(output/'fasttext.bin'))
    encode = vectors(ft)
    train_x, dev_x = list(map(encode,train_words)), list(map(encode,dev_words))
    torch.manual_seed(SEED)
    model = Classifier()
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    counts = torch.stack([torch.bincount(y[:,j], minlength=4) for j in range(10)])
    weights = (len(y)/(4*counts.clamp_min(1))).sqrt().clamp_max(5)
    weights /= ((weights*counts).sum(1)/len(y)).unsqueeze(1)
    best, history = -1, []
    for epoch in range(1,13):
        model.train()
        for ids in torch.randperm(len(y)).split(64):
            logits = model(*batch(train_x,ids))
            loss = nn.functional.cross_entropy(logits.transpose(1,2),y[ids],reduction='none')
            loss = (loss*weights[torch.arange(10),y[ids]]).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0)
            opt.step()
        score,_ = report(dev_y.numpy(),predict(model,dev_x))
        history.append(score)
        print(f'Epoch {epoch}, Dev {score:.5f}',flush=True)
        if score > best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(),output/'bilstm.pt')
        if epoch-best_epoch >= 3:
            break
    model.load_state_dict(torch.load(output/'bilstm.pt',weights_only=True))
    result = dict(best_epoch=best_epoch,history=history,seed=SEED)
    for split in ['Dev','Test']:
        words, gold = read_split(directory,split)
        pred = predict(model,list(map(encode,words)))
        score,pairs = report(gold.numpy(),pred)
        result[split] = dict(n=len(words),joint_macro_f1_30=score)
        with (output/(split.lower()+'-pairs.csv')).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=pairs[0].keys())
            writer.writeheader();writer.writerows(pairs)
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--out',type=Path,default=Path('research/results'))
    parser.add_argument('--text',help='Predict with the saved checkpoint')
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.text is None:
        train(args.data,args.out)
    else:
        model=Classifier()
        model.load_state_dict(torch.load(args.out/'bilstm.pt',weights_only=True))
        ft=fasttext.load_model(str(args.out/'fasttext.bin'))
        p=predict(model,[vectors(ft)(tokens(args.text))])[0]
        print(json.dumps({a:LABELS[v] for a,v in zip(ASPECTS,p) if v},ensure_ascii=False))
