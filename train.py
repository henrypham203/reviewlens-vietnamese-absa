"""Fine-tune BamiBERT on UIT-ViSFD and export the Dev-selected checkpoint."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

if __name__ != "__main__":
    raise ImportError("Run train.py as a CLI; use inference.Predictor for serving.")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--run-name", default=datetime.now(timezone.utc).strftime("bami_%Y%m%d_%H%M%S_%f"))
parser.add_argument("--output", type=Path, default=Path("runs"))
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--search", choices=["quick", "standard", "extended"], default="standard")
parser.add_argument("--cpu", action="store_true", help="Allow a slow CPU training run")
parser.add_argument("--revision", help="Hugging Face commit used for the encoder")
args = parser.parse_args()


#@title 1B. Cấu hình
RUN_NAME = args.run_name #@param {type:"string"}
SEARCH_MODE = args.search #@param ["quick", "standard"]
MAX_EPOCHS = 10 #@param {type:"integer"}
PATIENCE = 3 #@param {type:"integer"}
MAX_LENGTH = 256 #@param [128, 256, 384, 512] {type:"raw"}
BATCH_SIZE = 8 #@param {type:"integer"}
GRAD_ACCUM = 4 #@param {type:"integer"}
SEED = args.seed #@param {type:"integer"}
RUN_EXTRA_SEEDS = False #@param {type:"boolean"}
ALLOW_CPU_TRAIN = args.cpu #@param {type:"boolean"}
VISOBERT_V4_DEV = 0.6344194466
# Historical Dev reference, NOT a BamiBERT result.

from pathlib import Path
import os, json, math, gc, random, time, hashlib, re, html, unicodedata, io, zipfile, urllib.request, shutil, subprocess, sys
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer, AutoConfig, get_linear_schedule_with_warmup
from huggingface_hub import HfApi
from sklearn.metrics import precision_recall_fscore_support as prfs, accuracy_score, confusion_matrix, precision_recall_curve, average_precision_score
from IPython.display import display, clear_output
from tqdm.auto import tqdm
assert torch.cuda.is_available() or ALLOW_CPU_TRAIN, 'Chọn T4 GPU; hoặc bật ALLOW_CPU_TRAIN để chấp nhận train CPU chậm.'
assert MAX_EPOCHS > 0 and PATIENCE > 0 and BATCH_SIZE > 0 and GRAD_ACCUM > 0
assert SEARCH_MODE in ('quick','standard','extended')
assert re.fullmatch(r'[A-Za-z0-9_-]+', RUN_NAME), 'Tên run chỉ dùng chữ, số, _ và -'
# Lưu trên runtime Colab; không dùng Google Drive.
BASE = args.output.resolve()
ROOT = BASE / RUN_NAME
DATA, OUT = ROOT/'data', ROOT/'reports'
ROOT.mkdir(parents=True, exist_ok=False)
for p in (DATA, OUT): p.mkdir()
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
MODEL_ID = 'Qualcomm-AI-Research/BamiBERT'
print('Thiết bị:',torch.cuda.get_device_name(0) if USE_AMP else 'CPU (train chậm)', '| PyTorch:', torch.__version__)
print('Run:',ROOT, '| Effective batch:', BATCH_SIZE*GRAD_ACCUM)
(ROOT/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True))
sns.set_theme(style='whitegrid')
import transformers, huggingface_hub, tokenizers
print('HF thực sự đang dùng:',transformers.__version__,huggingface_hub.__version__,tokenizers.__version__)
assert transformers.__version__=='4.57.6' and huggingface_hub.__version__=='0.36.2'
save_environment = {'transformers':transformers.__version__,'hub':huggingface_hub.__version__,
                    'torch':torch.__version__,'numpy':np.__version__}
(ROOT/'active_environment.json').write_text(json.dumps(save_environment,indent=2))



ASPECTS = ['BATTERY', 'CAMERA', 'DESIGN', 'FEATURES', 'GENERAL',
           'PERFORMANCE', 'PRICE', 'SCREEN', 'SER&ACC', 'STORAGE']

LABELS = ['NONE', 'Negative', 'Neutral', 'Positive']

EXPECTED_SHA256 = {
    'Train': 'cd4426cfffdf574e2a46513692ddb0d343334fb4409b7850318dba479878eb7b',
    'Dev': 'ab29bf9e7a2002013e8670c110685a1ea14eda3f87a575f01e9ccb4dd4d9da51',
    'Test': 'a30901f08b907f2a9df094626dbe96dcdfb01845fa7d152408aff20bc9785bd9',
}

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default), encoding='utf-8')

def _json_default(obj):
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj).__name__)

def parse_label(raw):
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f'Missing label: {raw!r}')
    tokens = re.findall(r'\{([^{}]+)\}', raw)
    if not tokens or re.sub(r'\{[^{}]+\}|[;\s]', '', raw):
        raise ValueError(f'Malformed label: {raw!r}')
    row = np.zeros(len(ASPECTS), dtype=np.int64)
    seen = set()
    others = False
    for item in tokens:
        if item == 'OTHERS':
            others = True
            continue
        pair = item.split('#')
        if len(pair) != 2:
            raise ValueError(f'Bad annotation: {item!r}')
        aspect, polarity = pair
        if aspect not in ASPECTS or polarity not in LABELS[1:]:
            raise ValueError(f'Unknown annotation: {item!r}')
        if aspect in seen:
            raise ValueError(f'Duplicate/conflicting aspect: {raw!r}')
        seen.add(aspect)
        row[ASPECTS.index(aspect)] = LABELS.index(polarity)
    return row, others

def load_split(path, split):
    df = pd.read_csv(path, keep_default_na=False)
    if not {'comment', 'label'}.issubset(df.columns):
        raise ValueError('CSV must have original columns comment and label')
    df = df.copy()
    df['review'] = df['comment'].astype(str)
    df['text'] = df['review'].map(normalize)
    if (df['text'] == '').any():
        raise ValueError('An empty review exists; do not silently drop it')
    df['sample_id'] = [f'{split}:{i:05d}' for i in range(len(df))]
    df['split'] = split
    parsed = [parse_label(raw) for raw in df['label']]
    y = np.stack([p[0] for p in parsed])
    df['has_OTHERS'] = [p[1] for p in parsed]
    return df, y

def audit_splits(splits, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, (d, y) in splits.items():
        rows.append({'split': name, 'rows': len(d),
                     'normalized_within_duplicates': int(d.text.duplicated().sum()),
                     'others_rows': int(d.has_OTHERS.sum())})
        pd.DataFrame({a: np.bincount(y[:, j], minlength=4) for j, a in enumerate(ASPECTS)},
                     index=LABELS).T.to_csv(out / f'{name}_label_counts.csv', index_label='aspect')
    pairs = []
    names = list(splits)
    for idx, left in enumerate(names):
        d1 = splits[left][0]
        for right in names[idx+1:]:
            d2 = splits[right][0]
            merged = d1[['text', 'sample_id']].merge(d2[['text', 'sample_id']], on='text',
                       suffixes=('_left', '_right'))
            for r in merged.itertuples(index=False):
                pairs.append({'left': left, 'right': right,
                              'left_id': r.sample_id_left, 'right_id': r.sample_id_right})
    pd.DataFrame(pairs, columns=['left', 'right', 'left_id', 'right_id']).to_csv(
        out/'cross_split_overlap.csv', index=False)
    pd.DataFrame(rows).to_csv(out/'data_audit.csv', index=False)
    return pd.DataFrame(rows), pd.DataFrame(pairs)

def scores(y, pred):
    """10 aspects x 4 classes; fixed 30 joint binary indicators."""
    y, pred = np.asarray(y), np.asarray(pred)
    if y.ndim != 2 or y.shape[1] != 10 or y.shape != pred.shape:
        raise ValueError('Expected shape [n_reviews, 10] for both gold/pred')
    if not np.isin(y, range(4)).all() or not np.isin(pred, range(4)).all():
        raise ValueError('Labels must use IDs 0..3')
    overall = {'pair_accuracy': float((y == pred).mean()),
               'review_exact_match': float((y == pred).all(axis=1).mean())}

    def add(name, yt, yp, labels=None):
        for avg in ('macro', 'micro'):
            precision, recall, f1, _ = prfs(yt, yp, labels=labels,
                                           average=avg, zero_division=0)
            overall[f'{name}_{avg}_precision'] = float(precision)
            overall[f'{name}_{avg}_recall'] = float(recall)
            overall[f'{name}_{avg}_f1'] = float(f1)

    add('fourclass', y.ravel(), pred.ravel(), labels=list(range(4)))
    add('aspect', (y != 0).astype(int), (pred != 0).astype(int))
    joint_true = np.stack([y == cls for cls in (1, 2, 3)], axis=2).reshape(len(y), 30)
    joint_pred = np.stack([pred == cls for cls in (1, 2, 3)], axis=2).reshape(len(y), 30)
    add('joint', joint_true, joint_pred)
    overall['joint_macro_f1_30'] = overall['joint_macro_f1']
    overall['gold_present_pairs'] = int((y != 0).sum())
    aspects, classes = [], []
    for j, aspect in enumerate(ASPECTS):
        prec, rec, f1, supp = prfs(y[:, j], pred[:, j], labels=range(4), zero_division=0)
        pres = prfs(y[:, j] != 0, pred[:, j] != 0, average='binary', zero_division=0)
        joint = prfs(joint_true[:, j*3:j*3+3], joint_pred[:, j*3:j*3+3],
                     average='macro', zero_division=0)
        for k, lab in enumerate(LABELS):
            classes.append({'aspect': aspect, 'label': lab, 'precision': prec[k],
                            'recall': rec[k], 'f1': f1[k], 'support': int(supp[k])})
        aspects.append({'aspect': aspect, 'accuracy': accuracy_score(y[:, j], pred[:, j]),
                        'macro_f1': float(f1.mean()), 'detection_f1': float(pres[2]),
                        'joint_macro_f1': float(joint[2]),
                        'present_support': int((y[:, j] != 0).sum())})
    return overall, pd.DataFrame(aspects), pd.DataFrame(classes)

def normalize(text):
    if not isinstance(text,str): raise ValueError('Review phải là chuỗi')
    text = unicodedata.normalize('NFC', html.unescape(text))
    text = text.replace('\\n',' ').replace('\\r',' ').replace('\\t',' ')
    return re.sub(r'\s+',' ',text).strip()


#@title 2B. Tải dataset trực tiếp, không mount Drive
from pathlib import Path
import urllib.request, zipfile, io, hashlib, time

if not all(k in globals() for k in ('DATA','OUT','EXPECTED_SHA256','load_split','audit_splits')):
    raise RuntimeError('Chạy ô 1B và 2A (parser/evaluator) trước, rồi chạy lại ô này. Không cần mount Drive.')

DATASET_URL = 'https://raw.githubusercontent.com/LuongPhan/UIT-ViSFD/main/UIT-ViSFD.zip'
DATA.mkdir(parents=True, exist_ok=True)

def fetch_dataset_direct(url, destination, expected, attempts=3):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    def verified(split, digest):
        p = destination / f'{split}.csv'
        return p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == digest
    if all(verified(s, h) for s,h in expected.items()):
        print('Đã có dataset đúng checksum, dùng lại file local.')
        return
    for attempt in range(1, attempts + 1):
        try:
            print(f'Tải dataset trực tiếp ({attempt}/{attempts})...')
            request = urllib.request.Request(url, headers={'User-Agent': 'ReviewLens-ABSA/1.0'})
            with urllib.request.urlopen(request, timeout=120) as response:
                payload = response.read()
            checked = {}
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                for split,digest in expected.items():
                    candidates = [name for name in archive.namelist()
                                  if name.rsplit('/',1)[-1] == f'{split}.csv']
                    if len(candidates) != 1:
                        raise ValueError(f'ZIP cần đúng một {split}.csv')
                    content = archive.read(candidates[0])
                    if hashlib.sha256(content).hexdigest() != digest:
                        raise ValueError(f'Sai SHA-256 của {split}; dừng để kiểm tra nguồn dữ liệu.')
                    checked[split] = content
            # Chỉ ghi sau khi cả ba split đều được xác minh.
            for split,content in checked.items():
                target = destination / f'{split}.csv'
                temporary = target.with_suffix('.csv.tmp')
                temporary.write_bytes(content)
                temporary.replace(target)
            print('Đã tải và xác minh đủ Train / Dev / Test.')
            return
        except ValueError:
            raise
        except Exception as error:
            if attempt == attempts:
                raise RuntimeError(f'Không tải được dataset sau {attempts} lần. Kiểm tra mạng rồi chạy lại riêng ô này. {error}') from error
            time.sleep(2)

bundled = Path(__file__).resolve().parent / 'data'
for split, digest in EXPECTED_SHA256.items():
    source = bundled / f'{split}.csv'
    if source.is_file() and sha(source) == digest:
        shutil.copy2(source, DATA / source.name)
fetch_dataset_direct(DATASET_URL, DATA, EXPECTED_SHA256)
train = load_split(DATA/'Train.csv', 'train')
dev = load_split(DATA/'Dev.csv', 'dev')
assert len(train[0]) == 7786 and len(dev[0]) == 1112
print('Train:',train[1].shape,'Dev:',dev[1].shape,'| Chưa đọc nhãn Test')
print('Thư mục dataset:',DATA)
display(train[0][['sample_id','review','label']].head())
audit, overlaps = audit_splits({'train':train,'dev':dev}, OUT)
display(audit)
print('Số cặp review trùng sau chuẩn hóa giữa Train–Dev:',len(overlaps))
print('Giữ split gốc; không âm thầm xóa hay chuyển mẫu.')


#@title 2B. Tự kiểm tra parser và metric bằng dữ liệu giả (không phải kết quả mô hình)
a,_=parse_label('{BATTERY#Positive};{SCREEN#Negative};')
assert a[ASPECTS.index('BATTERY')]==3 and a[ASPECTS.index('SCREEN')]==1
assert not parse_label('{OTHERS};')[0].any()
for bad in ('{UNKNOWN#Positive};','{BATTERY#Positive};{BATTERY#Negative};'):
    try: parse_label(bad)
    except ValueError: pass
    else: raise AssertionError('Parser phải từ chối nhãn sai')
y=np.tile(np.arange(4)[:,None],(1,10))
assert scores(y,y)[0]['joint_macro_f1_30']==1
assert scores(y,np.zeros_like(y))[0]['joint_micro_f1']==0
print('Parser / metric smoke checks: PASS')


counts=pd.DataFrame({a:np.bincount(train[1][:,j],minlength=4) for j,a in enumerate(ASPECTS)},index=LABELS).T
fig,axes=plt.subplots(1,2,figsize=(16,5))
counts.plot.bar(stacked=True,ax=axes[0],title='Train: phân bố 4 trạng thái')
sns.heatmap(counts[LABELS[1:]],annot=True,fmt='d',cmap='Blues',ax=axes[1])
axes[1].set_title('Train: số mẫu sentiment (không gồm NONE)')
fig.tight_layout();fig.savefig(OUT/'train_distribution.png',dpi=160);plt.close(fig)
# Resolve một lần rồi giữ nguyên revision trong cả run.
revision_file=ROOT/'model_revision.json'
if revision_file.exists(): REVISION=json.loads(revision_file.read_text())['revision']
else:
    REVISION=HfApi().model_info(MODEL_ID, revision=args.revision).sha
    save_json({'model_id':MODEL_ID,'revision':REVISION},revision_file)
tokenizer=AutoTokenizer.from_pretrained(MODEL_ID,revision=REVISION,use_fast=True)
config=AutoConfig.from_pretrained(MODEL_ID,revision=REVISION)
assert MAX_LENGTH<=config.max_position_embeddings-config.pad_token_id-1
lengths={}
for name,pair in [('train',train),('dev',dev)]:
    lengths[name]=np.array([len(tokenizer(t,truncation=False)['input_ids']) for t in pair[0].text])
    print(name, 'median/p95/max=',np.percentile(lengths[name],[50,95,100]),
          'truncated=',round(float((lengths[name]>MAX_LENGTH).mean()),4))
fig,ax=plt.subplots(figsize=(9,4))
for name,l in lengths.items(): sns.histplot(l,bins=40,element='step',fill=False,label=name,ax=ax)
ax.axvline(MAX_LENGTH,color='red',linestyle='--',label=f'max length={MAX_LENGTH}')
ax.legend();ax.set_xlabel('Token count (có special tokens)');fig.tight_layout()
fig.savefig(OUT/'token_lengths.png',dpi=160);plt.close(fig)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False

class ReviewDataset(Dataset):
    def __init__(self,pair):
        self.enc=tokenizer(pair[0].text.tolist(),truncation=True,max_length=MAX_LENGTH,padding=False)
        self.y=pair[1]
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return {k:v[i] for k,v in self.enc.items()},self.y[i]

def collate(rows):
    enc,y=zip(*rows)
    batch=tokenizer.pad(list(enc),padding=True,pad_to_multiple_of=8,return_tensors='pt')
    return batch,torch.tensor(np.stack(y),dtype=torch.long)

def loader(ds,shuffle=False):
    return DataLoader(ds,batch_size=BATCH_SIZE,shuffle=shuffle,collate_fn=collate,num_workers=0,pin_memory=USE_AMP)

class BamiABSA(nn.Module):
    def __init__(self,pretrained=True,mode='flat'):
        super().__init__(); self.mode=mode
        if pretrained:
            self.encoder, info = AutoModel.from_pretrained(
                MODEL_ID, revision=REVISION, add_pooling_layer=False, output_loading_info=True)
            assert not info.get('missing_keys'), f"Thiếu weights encoder: {info.get('missing_keys')}"
            assert not info.get('mismatched_keys'), 'Encoder shape mismatch'
        else:
            self.encoder=AutoModel.from_config(config,add_pooling_layer=False)
        h=config.hidden_size
        self.dropout=nn.Dropout(0.1)
        if mode=='flat':
            self.head=nn.Linear(h,40)
        elif mode=='attention':
            self.queries=nn.Parameter(torch.empty(10,h))
            nn.init.normal_(self.queries,std=0.02)
            self.keys=nn.Linear(h,h)
            self.fusion=nn.Sequential(nn.Linear(2*h,h),nn.GELU(),nn.LayerNorm(h),nn.Dropout(0.1))
            self.heads=nn.ModuleList([nn.Linear(h,4) for _ in range(10)])
        else: raise ValueError(mode)
    def forward(self,**batch):
        tokens=self.encoder(**batch).last_hidden_state
        if self.mode=='flat': return self.head(self.dropout(tokens[:,0])).reshape(-1,10,4)
        # Attention riêng từng aspect; mask padding để không học từ token đệm.
        att=torch.einsum('bth,ah->bat',torch.tanh(self.keys(tokens)),self.queries)
        att=att.float()/math.sqrt(tokens.shape[-1])
        att=att.masked_fill(~batch['attention_mask'][:,None,:].bool(),-1e4).softmax(-1)
        local=torch.einsum('bat,bth->bah',att.to(tokens.dtype),tokens)
        global_cls=tokens[:,0,None,:].expand(-1,10,-1)
        feature=self.fusion(torch.cat([local,global_cls],-1))
        return torch.stack([head(feature[:,j]) for j,head in enumerate(self.heads)],1)

def class_weights(y):
    counts=np.stack([np.bincount(y[:,j],minlength=4) for j in range(10)])
    w=np.minimum(np.sqrt(len(y)/(4*np.maximum(counts,1))),5.0)
    w/=((w*counts).sum(axis=1,keepdims=True)/len(y))
    return torch.tensor(w,dtype=torch.float32,device=DEVICE)

WEIGHTS=class_weights(train[1])
class AspectLoss(nn.Module):
    def __init__(self,weighted):
        super().__init__();self.register_buffer('w',WEIGHTS if weighted else torch.ones_like(WEIGHTS))
    def forward(self,z,y):
        raw=nn.functional.cross_entropy(z.reshape(-1,4),y.reshape(-1),reduction='none').view(-1,10)
        weights=self.w[torch.arange(10,device=y.device)[None,:],y]
        return (raw*weights).mean()

def symmetric_kl(z1,z2):
    # Tính bằng float32; sum lớp rồi mean trên review × aspect.
    lp1=z1.float().log_softmax(-1); lp2=z2.float().log_softmax(-1)
    return 0.5*((lp1.exp()*(lp1-lp2)).sum(-1)+(lp2.exp()*(lp2-lp1)).sum(-1)).mean()

train_ds,dev_ds=ReviewDataset(train),ReviewDataset(dev)
@torch.no_grad()
def predict_loader(model,dl,criterion=None):
    model.eval(); logits=[]; loss_sum=0;n=0
    for b,y in dl:
        b={k:v.to(DEVICE) for k,v in b.items()};y=y.to(DEVICE)
        with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=USE_AMP):
            z=model(**b);loss=criterion(z,y) if criterion else None
        logits.append(z.float().cpu().numpy());n+=len(y)
        if loss is not None: loss_sum+=loss.item()*len(y)
    return np.concatenate(logits),loss_sum/max(n,1)

def atomic_save(obj,path):
    tmp=Path(str(path)+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)

def load_model(path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=BamiABSA(pretrained=False,mode='attention' if 'queries' in state else 'flat')
    model.load_state_dict(state)
    return model.to(DEVICE).eval()

def fit_trial(spec):
    folder=ROOT/spec['name'];folder.mkdir(exist_ok=True)
    if (folder/'done.json').exists():
        print('Đã hoàn tất, dùng lại:',spec['name']);return json.loads((folder/'done.json').read_text())
    seed_all(spec['seed']);model=BamiABSA(mode=spec['mode']).to(DEVICE)
    # Smoke check: no optimizer update, clear gradients and reset seed afterwards.
    model.eval()
    sb, sy = collate([train_ds[0]])
    sb={k:v.to(DEVICE) for k,v in sb.items()};sy=sy.to(DEVICE)
    sz=model(**sb);assert tuple(sz.shape)==(1,10,4)
    sl=AspectLoss(spec['weighted'])(sz,sy)
    assert torch.isfinite(sl), 'Smoke loss NaN/Inf'
    sl.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum()>0
               for p in model.encoder.parameters()), 'Encoder không nhận gradient'
    if spec['mode']=='attention':
        assert model.queries.grad is not None and torch.isfinite(model.queries.grad).all()
    model.zero_grad(set_to_none=True)
    del sb,sy,sz,sl
    seed_all(spec['seed'])
    print('Pretrained forward/backward: PASS')
    train_dl=loader(train_ds,True);dev_dl=loader(dev_ds)
    criterion=AspectLoss(spec['weighted'])
    groups=[{'params':[p for n,p in model.named_parameters() if p.requires_grad and not any(x in n for x in ('bias','LayerNorm.weight'))],'weight_decay':0.01},
            {'params':[p for n,p in model.named_parameters() if p.requires_grad and any(x in n for x in ('bias','LayerNorm.weight'))],'weight_decay':0.0}]
    opt=torch.optim.AdamW(groups,lr=spec['lr'])
    steps=math.ceil(len(train_dl)/GRAD_ACCUM)*MAX_EPOCHS
    sched=get_linear_schedule_with_warmup(opt,int(steps*0.1),steps)
    scaler=torch.amp.GradScaler('cuda',enabled=USE_AMP)
    history=[];best=-1.;bad=0;start=0;best_epoch=0
    if (folder/'last.pt').exists():
        # Chỉ load checkpoint tự tạo trong run này; có optimizer/RNG nên weights_only=False.
        ck=torch.load(folder/'last.pt',map_location='cpu',weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler'])
        history=ck['history'];best=ck['best'];bad=ck['bad'];start=ck['epoch']+1;best_epoch=ck['best_epoch']
        random.setstate(ck['python_rng']);np.random.set_state(ck['numpy_rng']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng']) if USE_AMP else None
        del ck; print('Resume epoch',start+1)
    for epoch in range(start,MAX_EPOCHS):
        if bad>=PATIENCE: break
        model.train();opt.zero_grad(set_to_none=True);total=0.;seen=0;tic=time.time()
        for step,(b,y) in enumerate(tqdm(train_dl,desc=f"{spec['name']} | epoch {epoch+1}")):
            b={k:v.to(DEVICE) for k,v in b.items()};y=y.to(DEVICE)
            # Chia theo số microbatch thực trong group cuối (có thể ngắn hơn GRAD_ACCUM).
            group_start=(step//GRAD_ACCUM)*GRAD_ACCUM
            group_size=min(GRAD_ACCUM,len(train_dl)-group_start)
            with torch.autocast(device_type=DEVICE.type,dtype=torch.float16,enabled=USE_AMP):
                z1=model(**b)
                loss=criterion(z1,y)
                if spec.get('rdrop',0)>0:
                    z2=model(**b)
                    loss=0.5*(loss+criterion(z2,y))+spec['rdrop']*symmetric_kl(z1,z2)
            if not torch.isfinite(loss): raise RuntimeError('Loss NaN/Inf; dừng để kiểm tra run')
            group_reviews=min(GRAD_ACCUM*BATCH_SIZE,len(train_ds)-group_start*BATCH_SIZE)
            scaler.scale(loss*len(y)/group_reviews).backward()
            total+=loss.item()*len(y);seen+=len(y)
            if (step+1)%GRAD_ACCUM==0 or step+1==len(train_dl):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old_scale=scaler.get_scale();scaler.step(opt);scaler.update()
                if scaler.get_scale()>=old_scale: sched.step()
                opt.zero_grad(set_to_none=True)
        z,vl=predict_loader(model,dev_dl,criterion)
        metric=scores(dev[1],z.argmax(-1))[0]
        row={'epoch':epoch+1,'train_loss':total/seen,'dev_loss':vl,'seconds':time.time()-tic,**metric}
        history.append(row);pd.DataFrame(history).to_csv(folder/'history.csv',index=False)
        current=metric['joint_macro_f1_30']
        if current>best+1e-6:
            best=current;best_epoch=epoch+1;bad=0
            atomic_save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/'best.pt')
        else: bad+=1
        atomic_save({'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'scaler':scaler.state_dict(),
                     'history':history,'best':best,'best_epoch':best_epoch,'bad':bad,'epoch':epoch,
                     'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
                     'cuda_rng':torch.cuda.get_rng_state_all() if USE_AMP else []},folder/'last.pt')
        print(f"Dev macro30={current:.4f} | best={best:.4f} @epoch {best_epoch}")
        seconds_mean=np.mean([r['seconds'] for r in history[-3:]])
        print(f'Trial này còn tối đa khoảng {(MAX_EPOCHS-epoch-1)*seconds_mean/60:.1f} phút + lưu checkpoint; early stopping có thể kết thúc sớm.')
    # Lưu logits Dev của từng trial để đối chiếu lỗi, không cần train lại.
    model.load_state_dict(torch.load(folder/'best.pt',map_location=DEVICE,weights_only=True))
    best_z,_=predict_loader(model,dev_dl)
    np.savez_compressed(folder/'dev_predictions.npz',logits=best_z,y=dev[1])
    result={**spec,'best_dev_macro30':best,'best_epoch':best_epoch}
    save_json(result,folder/'done.json')
    del model,opt,sched,scaler;gc.collect();torch.cuda.empty_cache()
    return result


#@title 4B. Khóa protocol và chạy tìm cấu hình (Dev only)
def trial(name,mode='flat',lr=2e-5,weighted=True,rdrop=0.):
    return dict(name=f'{name}_s{SEED}',mode=mode,lr=lr,weighted=weighted,rdrop=rdrop,seed=SEED)
TRIALS=[trial('bami_attn_lr2',mode='attention')]
if SEARCH_MODE in ('standard','extended'):
    TRIALS.append(trial('bami_attn_lr3',mode='attention',lr=3e-5))
if SEARCH_MODE=='extended':
    TRIALS.append(trial('bami_attn_rdrop',mode='attention',lr=2e-5,rdrop=0.5))
protocol={'architecture':'v4_matched_aspect_attention','loss_version':'weighted_ce_optional_rdrop','model':MODEL_ID,'revision':REVISION,'aspects':ASPECTS,'labels':LABELS,'trials':TRIALS,
          'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'max_length':MAX_LENGTH,'batch_size':BATCH_SIZE,
          'grad_accum':GRAD_ACCUM,'extra_seeds':RUN_EXTRA_SEEDS,'code_version':'bamibert_checked_1.1','device_type':DEVICE.type,'data_sha256':EXPECTED_SHA256,'normalization':'NFC+HTML+whitespace; preserve case/emoji',
          'test_status':'retrospective','primary_metric':'joint_macro_f1_30'}
if (ROOT/'protocol.json').exists():
    assert json.loads((ROOT/'protocol.json').read_text())==protocol, 'Cấu hình khác run cũ: đổi RUN_NAME rồi chạy lại.'
else: save_json(protocol,ROOT/'protocol.json')
if (ROOT/'frozen_manifest.json').exists():
    frozen=json.loads((ROOT/'frozen_manifest.json').read_text());leader=pd.read_csv(OUT/'dev_trials.csv')
    print('Run đã khóa: không tune lại.')
else:
    results=[fit_trial(t) for t in TRIALS]
    leader=pd.DataFrame(results).sort_values('best_dev_macro30',ascending=False,kind='stable')
    leader.to_csv(OUT/'dev_trials.csv',index=False)
    winner=leader.iloc[0].to_dict()
    shutil.copy2(ROOT/winner['name']/'best.pt',ROOT/'selected.pt')
    tokenizer.save_pretrained(ROOT/'tokenizer');config.save_pretrained(ROOT/'encoder_config')
    frozen={'selected':winner,'model_sha256':sha(ROOT/'selected.pt'),'protocol_sha256':sha(ROOT/'protocol.json'),
            'created_utc':pd.Timestamp.now(tz='UTC').isoformat()}
    save_json(frozen,ROOT/'frozen_manifest.json')
assert sha(ROOT/'selected.pt')==frozen['model_sha256']
assert sha(ROOT/'protocol.json')==frozen['protocol_sha256']
display(leader)
if 'selected_model' in globals():
    del selected_model;gc.collect();torch.cuda.empty_cache()
selected_model=load_model(ROOT/'selected.pt')
dev_logits,_=predict_loader(selected_model,loader(dev_ds))
np.savez_compressed(OUT/'dev_predictions.npz',logits=dev_logits,y=dev[1],model_sha=frozen['model_sha256'])
print('Selected:',frozen['selected']['name'])

print('BamiBERT Dev Macro30:',scores(dev[1],dev_logits.argmax(-1))[0]['joint_macro_f1_30'])


fig,axes=plt.subplots(len(TRIALS),2,figsize=(12,3.3*len(TRIALS)),squeeze=False)
for i,t in enumerate(TRIALS):
    h=pd.read_csv(ROOT/t['name']/'history.csv')
    h.plot(x='epoch',y=['train_loss','dev_loss'],ax=axes[i,0],title=t['name'])
    h.plot(x='epoch',y=['joint_macro_f1_30','joint_micro_f1'],ax=axes[i,1],ylim=(0,1))
fig.tight_layout();fig.savefig(OUT/'learning_curves.png',dpi=160);plt.close(fig)
fig,ax=plt.subplots(figsize=(9,4));sns.barplot(data=leader,x='name',y='best_dev_macro30',ax=ax)
ax.set_ylim(0,1);ax.tick_params(axis='x',rotation=20);ax.set_title('BamiBERT: lựa chọn cấu hình bằng Dev')
fig.tight_layout();fig.savefig(OUT/'dev_trials.png',dpi=160);plt.close(fig)
if RUN_EXTRA_SEEDS:
    w=frozen['selected'];seed_rows=[w]
    # Giải phóng model inference trong lúc train từng seed để tiết kiệm VRAM.
    del selected_model;gc.collect();torch.cuda.empty_cache()
    for seed in (17,2026):
        if seed==SEED: continue
        spec={'name':f"stability_{w['name']}_s{seed}",'lr':float(w['lr']),'weighted':bool(w['weighted']),'seed':seed,'mode':w['mode'],'rdrop':float(w['rdrop'])}
        seed_rows.append(fit_trial(spec))
    stability=pd.DataFrame(seed_rows);stability.to_csv(OUT/'seed_stability_dev.csv',index=False)
    display(stability[['seed','best_dev_macro30','best_epoch']])
    print('Dev mean ± sample std:',stability.best_dev_macro30.mean(),stability.best_dev_macro30.std(ddof=1))
    selected_model=load_model(ROOT/'selected.pt')
else: print('Chưa chạy kiểm tra nhiều seed; không kết luận độ ổn định giữa các lần train.')


bami_score=float(frozen['selected']['best_dev_macro30'])
comparison=pd.DataFrame([
 {'model':'ViSoBERT V4 (historical selected)','dev_joint_macro30':VISOBERT_V4_DEV,'status':'historical; no rerun'},
 {'model':'BamiBERT (current selected)','dev_joint_macro30':bami_score,'status':'measured this run'}])
comparison['percent']=comparison.dev_joint_macro30*100
comparison.to_csv(OUT/'comparison_visobert_v4.csv',index=False)
display(comparison)
print(f'Chênh lệch BamiBERT - ViSoBERT V4: {(bami_score-VISOBERT_V4_DEV)*100:+.2f} điểm phần trăm')
print('Đây là so sánh Dev sau lựa chọn cấu hình, chưa phải bằng chứng vượt trội ổn định hay so sánh Test.')
fig,ax=plt.subplots(figsize=(9,4))
ax.bar(comparison.model,comparison.percent);ax.set_ylim(0,100);ax.set_ylabel('Dev Joint Macro-F1 (%)')
fig.tight_layout();fig.savefig(OUT/'comparison_visobert_v4.png',dpi=160);plt.close(fig)


#@title 5B. Chẩn đoán Dev trước Test
met,per,classes=scores(dev[1],dev_logits.argmax(-1))
classes['train_support']=[int((train[1][:,ASPECTS.index(a)]==LABELS.index(l)).sum()) for a,l in zip(classes.aspect,classes.label)]
classes.to_csv(OUT/'dev_class_diagnostic.csv',index=False)
display(classes[classes.label!='NONE'].sort_values('f1').head(15))
rows=[];pred=dev_logits.argmax(-1)
for i,j in np.argwhere(pred!=dev[1]):
    kind='missed' if pred[i,j]==0 else ('spurious' if dev[1][i,j]==0 else 'sentiment')
    rows.append({'id':dev[0].iloc[i].sample_id,'review':dev[0].iloc[i].review,'aspect':ASPECTS[j],
                 'gold':LABELS[dev[1][i,j]],'pred':LABELS[pred[i,j]],'error_type':kind})
errs=pd.DataFrame(rows,columns=['id','review','aspect','gold','pred','error_type'])
errs.to_csv(OUT/'dev_errors.csv',index=False);display(errs.error_type.value_counts())
save_json(met,OUT/'dev_metrics.json')
# Phiếu đọc lỗi: bạn điền lý do thủ công, model không tự coi suy đoán là gold.
review_sheet=errs.groupby('error_type',group_keys=False).head(20).copy()
review_sheet['manual_reason']='';review_sheet['note']=''
review_sheet.to_csv(OUT/'dev_manual_review.csv',index=False)


#@title 5C. F1, số mẫu và ma trận nhầm lẫn trên Dev
met,per,classes=scores(dev[1],dev_logits.argmax(-1))
per.to_csv(OUT/'dev_per_aspect.csv',index=False)
classes.to_csv(OUT/'dev_per_class.csv',index=False)

def evaluation_figures(y,z,split):
    pred=z.argmax(-1)
    _,_,cls=scores(y,pred)
    fig,axes=plt.subplots(1,2,figsize=(14,6))
    for ax,field,title in zip(axes,['f1','support'],['F1 (cao hơn tốt hơn)','Gold support (số mẫu thật)']):
        table=cls[cls.label!='NONE'].pivot(index='aspect',columns='label',values=field).reindex(index=ASPECTS,columns=LABELS[1:])
        sns.heatmap(table,annot=True,fmt='.2f' if field=='f1' else '.0f',cmap='YlGnBu',ax=ax,
                    **({'vmin':0,'vmax':1} if field=='f1' else {}))
        ax.set_title(f'{split}: {title}')
    fig.tight_layout();fig.savefig(OUT/f'{split}_f1_support.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,5,figsize=(22,9))
    for j,ax in enumerate(axes.flat):
        cm=confusion_matrix(y[:,j],pred[:,j],labels=range(4))
        denominator=cm.sum(1,keepdims=True)
        normalized=np.divide(cm,denominator,out=np.zeros_like(cm,dtype=float),where=denominator!=0)
        sns.heatmap(normalized,annot=True,fmt='.2f',vmin=0,vmax=1,cmap='Blues',cbar=False,
                    xticklabels=LABELS,yticklabels=LABELS,ax=ax)
        ax.set_title(ASPECTS[j]);ax.set_xlabel('Predicted');ax.set_ylabel('Gold')
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(OUT/f'{split}_confusion_{ASPECTS[j].replace("&","_")}.csv')
    fig.tight_layout();fig.savefig(OUT/f'{split}_confusion.png',dpi=160);plt.close(fig)
    print('Mỗi hàng là nhãn thật; đường chéo = recall, KHÔNG phải F1. Hàng không có mẫu được hiển thị 0.')

evaluation_figures(dev[1],dev_logits,'dev')


@torch.no_grad()
def predict_review(text,show_none=True):
    text=normalize(text)
    if not text: raise ValueError('Vui lòng nhập review không rỗng.')
    full_length=len(tokenizer(text,truncation=False)['input_ids'])
    b=tokenizer(text,return_tensors='pt',truncation=True,max_length=MAX_LENGTH)
    selected_model.eval()
    z=selected_model(**{k:v.to(DEVICE) for k,v in b.items()})
    prob=z.float().softmax(-1)[0].cpu().numpy();pred=prob.argmax(-1)
    table=pd.DataFrame({'aspect':ASPECTS,'prediction':[LABELS[k] for k in pred],
                        'confidence':prob[np.arange(10),pred],'P(present)':1-prob[:,0],
                        **{f'P({lab})':prob[:,k] for k,lab in enumerate(LABELS)}})
    if not show_none: table=table[table.prediction!='NONE']
    return table,{'token_count':full_length,'max_length':MAX_LENGTH,'truncated':full_length>MAX_LENGTH}

#@title 7A. Ô nhập Colab (phương án đơn giản, không cần widget)
REVIEW_TEXT = "Pin dùng lâu, màn hình đẹp nhưng camera chụp đêm hơi tệ." #@param {type:"string"}
SHOW_NONE = True #@param {type:"boolean"}
table,info=predict_review(REVIEW_TEXT,SHOW_NONE)
print(info);display(table.round(4))


shutil.copy2(Path(__file__).with_name('inference.py'), ROOT/'inference.py')

#@title 8A. Kiểm tra nạp lại model đã xuất
# Thư mục ROOT đã có weights, tokenizer, config, inference.py.
# Cell này xác nhận predictions trước/sau reload khớp nhau.
import importlib.util
spec=importlib.util.spec_from_file_location('bami_v1_inference',ROOT/'inference.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
before,_=predict_review('Pin tốt nhưng camera kém.',True)
del selected_model;gc.collect();torch.cuda.empty_cache()
reloaded=module.Predictor(ROOT,device=str(DEVICE))
after=reloaded.predict('Pin tốt nhưng camera kém.')
assert before.prediction.tolist()==after['labels'], 'Reload không khớp nhãn!'
assert np.allclose(before[[f'P({l})' for l in LABELS]].to_numpy(),after['probabilities'],atol=1e-5)
selected_model=reloaded.model
print('PASS: model nạp lại cho cùng nhãn và xác suất.')


dev[0][['sample_id', 'review']].to_csv(OUT/'dev_reviews.csv', index=False)
repo_path = Path(__file__).resolve().parent
commit = subprocess.run(['git', '-C', str(repo_path), 'rev-parse', 'HEAD'], capture_output=True, text=True) if shutil.which('git') else None
save_json({'run_name': RUN_NAME, 'git_commit': commit.stdout.strip() if commit and commit.returncode == 0 else None,
           'train_script_sha256': sha(Path(__file__)), 'encoder_revision': REVISION,
           'model_sha256': frozen['model_sha256'], 'dev_joint_macro_f1_30': bami_score,
           'dev_reviews': len(dev[0]), 'seed': SEED}, OUT/'run.json')



for f in ('protocol.json','frozen_manifest.json','active_environment.json','model_revision.json'):
    shutil.copy2(ROOT/f,OUT/f)
report=f"""# BamiBERT V1 — UIT-ViSFD
- Model: {MODEL_ID}, revision: {REVISION}.
- Chosen trial: {frozen['selected']['name']}, best epoch: {frozen['selected']['best_epoch']}.
- Dev Joint Macro-F1 fixed-30: {bami_score:.6f}.
- Historical ViSoBERT V4 Dev reference: {VISOBERT_V4_DEV:.6f} (63.44%).
- Delta: {(bami_score-VISOBERT_V4_DEV)*100:+.3f} percentage points.
- Same dataset splits / evaluator / attention head / weighted CE as V4; different encoder/tokenizer.
- Selected using Dev. Different historical search budgets; single-seed results unless stability file exists.
- Test is retrospective if enabled; never use it for model selection.
- Model probabilities are uncalibrated. Smartphone domain only.
- Model card: https://huggingface.co/Qualcomm-AI-Research/BamiBERT
- Dataset: https://github.com/LuongPhan/UIT-ViSFD
"""
if (OUT/'test_metrics.json').exists():
    report+='\nTest metrics (retrospective):\n'+(OUT/'test_metrics.json').read_text()
else:
    report+='\nTest not evaluated.\n'
(OUT/'report.md').write_text(report,encoding='utf-8')
report_zip=shutil.make_archive(str(ROOT/'bamibert_v1_reports'),'zip',OUT)
model_zip=ROOT/'bamibert_v1_model.zip'
with zipfile.ZipFile(model_zip,'w',zipfile.ZIP_DEFLATED) as z:
    for name in ('selected.pt','protocol.json','frozen_manifest.json','inference.py','active_environment.json'):
        z.write(ROOT/name,name)
    for dirname in ('tokenizer','encoder_config'):
        for p in (ROOT/dirname).rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(ROOT)))
print('Model:', model_zip, '| Reports:', report_zip)
