# ÇKA Challenge — V21 HIZLI SÜRÜM (tek model)
# Tam sürümdeki 24 ağlık topluluktan yalnız en yüksek ağırlıklı aile alınır:
# legacy_30_tabm_lowfreq_muon (kosinüs girişli, 16 üyeli MLP, Muon + AdamW).
# Ön işleme, mimari, kayıp ve optimizer tam sürümle aynıdır; yalnız
# seed sayısı, epoch sayısı ve batch boyutu küçültülmüştür.
import os, time, math, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------ AYARLAR
PRESET = os.environ.get('PRESET', 'guclu')   # 'hizli' (tek seed, ~2 dk CPU) | 'guclu' (3 seed, tam veri)
PRESETS = {
    # tek ağ, kısa eğitim, %15 holdout ile macro-F1 gösterir
    'hizli': dict(epochs=40, batch=1024, seeds=[7101], holdout=0.15),
    # aynı ağın 3 seed'i ortalanır, tam sürüme yakın epoch, tüm veriyle eğitilir
    'guclu': dict(epochs=100, batch=512, seeds=[7101, 7102, 7103], holdout=0.0),
}
P = PRESETS[PRESET]
if os.environ.get('HOLDOUT'):
    P['holdout'] = float(os.environ['HOLDOUT'])   # örn. HOLDOUT=0.15 -> doğrulama F1'i de bas
CFG = dict(width=192, depth=3, dropout=0.1, embedding=8, sigma=0.1, members=16,
           lr=5e-4, muon_lr=1e-2, wd=1e-3, power=0.25, clip=5.0,
           batch=P['batch'], epochs=P['epochs'])   # tam sürüm: batch 512, epoch 149
SEEDS = P['seeds']
SEED = SEEDS[0]
HOLDOUT = P['holdout']   # >0: bu oranı ayırıp macro-F1 basar; 0: tüm veriyle eğitir

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if DEVICE.type == 'cuda':
    torch.set_float32_matmul_precision('high')
FEATURES = [f'f{i:02d}' for i in range(1, 31)]


def find_data_dir():
    if os.environ.get('DATA_DIR'):
        return Path(os.environ['DATA_DIR'])
    kg = Path('/kaggle/input')
    if kg.exists():
        found = sorted({p.parent for p in kg.rglob('train.csv') if (p.parent / 'test.csv').exists()})
        if len(found) != 1:
            raise ValueError('DATA_DIR belirt: ' + str(found))
        return found[0]
    return Path('dataset')


def macro_f1(y_true, pred):
    cm = np.bincount(6 * y_true + pred, minlength=36).reshape(6, 6)
    return float(np.mean(2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)))


# ------------------------------------------------------------------ AĞ
class CosineInput(nn.Module):            # her özelliği x ve d-1 kosinüs dalgasına açar
    def __init__(self, d, sigma):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(30, d - 1) * sigma)
        self.phase = nn.Parameter(torch.zeros(30, d - 1))
        self.alpha = nn.Parameter(torch.zeros(30, d))
        self.beta = nn.Parameter(torch.zeros(30, d))

    def forward(self, x):
        waves = torch.cos(x.unsqueeze(-1) * self.frequency + self.phase)
        values = torch.cat([x.unsqueeze(-1), waves], dim=-1)
        return (self.alpha * values + self.beta).flatten(1)


class SharedLinear(nn.Module):           # TabM: ortak ağırlık + üye başına r, s, bias
    def __init__(self, din, dout, k, first=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout, din))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k, din))
        self.s = nn.Parameter(torch.ones(k, dout))
        self.bias = nn.Parameter(torch.zeros(k, dout))
        if first:
            with torch.no_grad():
                self.r.normal_(0, 1)
                nn.init.uniform_(self.bias, -1 / math.sqrt(din), 1 / math.sqrt(din))

    def forward(self, x):
        return nn.functional.linear(x * self.r, self.weight) * self.s + self.bias


class TabMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.k = c['members']
        self.embedding = CosineInput(c['embedding'], c['sigma'])
        d = 30 * c['embedding']
        self.backbone = nn.ModuleList()
        for i in range(c['depth']):
            self.backbone.append(SharedLinear(d, c['width'], self.k, first=(i == 0)))
            d = c['width']
        self.drop = nn.Dropout(c['dropout'])
        self.head_weight = nn.Parameter(torch.empty(self.k, d, 6))
        self.head_bias = nn.Parameter(torch.zeros(self.k, 6))
        for k in range(self.k):
            nn.init.kaiming_uniform_(self.head_weight[k].T, a=math.sqrt(5))

    def forward(self, x):
        h = self.embedding(x)[:, None, :].expand(-1, self.k, -1)
        for layer in self.backbone:
            h = self.drop(torch.relu(layer(h)))
        return torch.einsum('bkd,kdc->bkc', h, self.head_weight) + self.head_bias


class LocalMuon(torch.optim.Optimizer):  # gizli matrisler için Muon (5 Newton-Schulz adımı)
    def __init__(self, params, lr, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, weight_decay=weight_decay, momentum=0.95))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g['params']:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st['v'] = torch.zeros_like(p)
                st['v'].mul_(g['momentum']).add_(p.grad, alpha=1 - g['momentum'])
                direction = p.grad * (1 - g['momentum']) + st['v'] * g['momentum']
                tr = direction.shape[0] > direction.shape[1]
                z = direction.T if tr else direction
                z = z / (z.norm() + 1e-7)
                for _ in range(5):
                    gram = z @ z.T
                    z = 3.4445 * z + (-4.7750 * gram + 2.0315 * (gram @ gram)) @ z
                upd = (z.T if tr else z) * math.sqrt(max(1, p.shape[0] / p.shape[1]))
                p.mul_(1 - g['lr'] * g['weight_decay'])
                p.add_(upd, alpha=-g['lr'])


@torch.inference_mode()
def predict(model, values):
    model.eval()
    out = []
    for i in range(0, len(values), 4096):
        xb = torch.as_tensor(values[i:i + 4096], dtype=torch.float32, device=DEVICE)
        out.append(model(xb).softmax(-1).mean(1).cpu().numpy())   # üyelerin ortalaması
    return np.concatenate(out)


# ------------------------------------------------------------------ VERİ
t0 = time.time()
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DATA_DIR = find_data_dir()
tr = pd.read_csv(DATA_DIR / 'train.csv')
te = pd.read_csv(DATA_DIR / 'test.csv')
sample = pd.read_csv(DATA_DIR / 'sample_submission.csv')
X = tr[FEATURES].to_numpy(np.float32)
y = tr.sinif.to_numpy(np.int64)
Xte = te[FEATURES].to_numpy(np.float32)
print('Cihaz:', DEVICE, '| train:', X.shape, '| test:', Xte.shape, flush=True)

if HOLDOUT > 0:
    ti, vi = train_test_split(np.arange(len(y)), test_size=HOLDOUT, stratify=y, random_state=SEED)
else:
    ti, vi = np.arange(len(y)), np.array([], dtype=np.int64)

scaler = StandardScaler().fit(X[ti])                       # yalnız eğitim kümesine fit
xt = torch.as_tensor(scaler.transform(X[ti]).astype(np.float32), device=DEVICE)
yt = torch.as_tensor(y[ti], device=DEVICE)

# ------------------------------------------------------------------ EĞİTİM
cnt = np.bincount(y[ti], minlength=6).astype(float)
w = cnt ** (-CFG['power']); w /= w.mean()                  # sınıf ağırlıkları (dengesizlik)
cw = torch.as_tensor(w, dtype=torch.float32, device=DEVICE)


def train_one(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    model = TabMLP(CFG).to(DEVICE)
    hidden = [l.weight for l in model.backbone]
    ids = {id(p) for p in hidden}
    opts = [LocalMuon(hidden, CFG['muon_lr'], CFG['wd']),
            torch.optim.AdamW([p for p in model.parameters() if id(p) not in ids],
                              lr=CFG['lr'], weight_decay=0.0)]
    for epoch in range(1, CFG['epochs'] + 1):
        model.train(); total = 0.0
        for ids_b in torch.randperm(len(ti), device=DEVICE).split(CFG['batch']):
            if len(ids_b) < 2:
                continue
            logits = model(xt[ids_b])                       # (B, üye, 6)
            labels = yt[ids_b][:, None].expand(-1, logits.shape[1]).reshape(-1)
            loss = nn.functional.cross_entropy(logits.reshape(-1, 6), labels, weight=cw)
            for o in opts: o.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG['clip'])
            for o in opts: o.step()
            total += float(loss.detach()) * len(ids_b)
        if epoch % 10 == 0 or epoch == 1:
            print(f'seed {seed} epoch {epoch:3d}  loss {total / len(ti):.4f}  [{time.time() - t0:.1f} sn]', flush=True)
    return model


Xv = scaler.transform(X[vi]).astype(np.float32) if len(vi) else None
Xt = scaler.transform(Xte).astype(np.float32)
pv = 0.0; pt = 0.0
for n, seed in enumerate(SEEDS, 1):
    m = train_one(seed)
    pt = pt + predict(m, Xt) / len(SEEDS)                   # seed ortalaması
    if Xv is not None:
        pv = pv + predict(m, Xv)
        print(f'  tek seed {seed} F1: {macro_f1(y[vi], predict(m, Xv).argmax(1)):.5f} | '
              f'{n} seed ortalaması F1: {macro_f1(y[vi], pv.argmax(1)):.5f}', flush=True)
    del m
train_sec = time.time() - t0

# ------------------------------------------------------------------ ÇIKTI
lookup = pd.Series(pt.argmax(1).astype(np.int64), index=te.id)
sub = sample[['id']].copy()
sub['sinif'] = sub.id.map(lookup).astype(np.int64)
assert sub.shape == (len(sample), 2) and sub.sinif.between(0, 5).all()

BASE = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('output')
OUT = BASE / 'v21_hizli'; OUT.mkdir(parents=True, exist_ok=True)
sub.to_csv(OUT / 'submission_hizli.csv', index=False)     # asıl submission.csv'nin üzerine yazmaz
print(f'YAZILDI {OUT / "submission_hizli.csv"} | preset {PRESET} | eğitim {train_sec:.1f} sn')