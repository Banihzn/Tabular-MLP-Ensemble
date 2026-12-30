# %% [markdown]
# # ÇKA Challenge V21 — 0.85322 V19 referansı üzerine hedefli deneyler
# Kullanıcının bildirdiği en yüksek Kaggle skoru 0.85322 (V19); dosya korunur.
# Yeni ayarlar yalnız train.csv geliştirme sonuçlarıyla karşılaştırılır.
# Hazır sınıflandırıcı, dış veri, hazır ağırlık veya test eğitimi yoktur.
# 0.90 hedefi garanti veya ölçülmüş sonuç olarak sunulmaz.

# %%
import os
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
import copy,gc,hashlib,json,math,random,time,platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
import sklearn
from sklearn.preprocessing import StandardScaler,QuantileTransformer
from sklearn.model_selection import StratifiedKFold,train_test_split
from sklearn.metrics import classification_report,confusion_matrix
if os.name=='nt' and os.environ.get('YSA_V11_HIGH_QOS')=='1':
    import ctypes
    from ctypes import wintypes
    class _TrainingPowerState(ctypes.Structure):
        _fields_=[('Version',wintypes.ULONG),('ControlMask',wintypes.ULONG),('StateMask',wintypes.ULONG)]
    _kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    _kernel.GetCurrentProcess.restype=wintypes.HANDLE
    _kernel.SetProcessInformation.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
    _power=_TrainingPowerState(1,1,0)
    _ok=_kernel.SetProcessInformation(_kernel.GetCurrentProcess(),4,ctypes.byref(_power),ctypes.sizeof(_power))
    print('Own training process HighQoS:',bool(_ok),flush=True)
DEVICE=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(4);torch.use_deterministic_algorithms(True)
if DEVICE.type=='cuda':
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
SEED=271828
STAGE='frozen_v21'
BASE=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('output')
OUT=BASE/'v21_final';(OUT/'checkpoints').mkdir(parents=True,exist_ok=True)
DATA_DIR=None
if DATA_DIR is None:
    choices=sorted({p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'test.csv').exists() and (p.parent/'sample_submission.csv').exists()}) if Path('/kaggle/input').exists() else [Path('dataset')]
    if len(choices)!=1:raise ValueError('DATA_DIR belirt: '+str(choices))
    DATA_DIR=choices[0]
DATA_DIR=Path(DATA_DIR)
tr=pd.read_csv(DATA_DIR/'train.csv');FEATURES=[f'f{i:02d}' for i in range(1,31)]
X=tr[FEATURES].to_numpy(dtype=np.float32);y=tr.sinif.to_numpy(dtype=np.int64)
assert set(tr.columns)==set(['id','sinif']+FEATURES) and tr.id.is_unique
assert X.shape==(18000,30) and np.isfinite(X).all() and set(y)==set(range(6))
TRAIN_HASH=hashlib.sha256((DATA_DIR/'train.csv').read_bytes()).hexdigest()
print('V21',STAGE,DEVICE,flush=True)




# %% [markdown]
# ## Kendi ağımız, kayıp, ölçekleme ve optimizer

# %%
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if DEVICE.type == 'cuda':
        torch.cuda.manual_seed_all(seed)

def macro_f1(y_true, p):
    cm = np.bincount(6*np.asarray(y_true, dtype=int)+p.argmax(1), minlength=36).reshape(6, 6)
    return float(np.mean(2*np.diag(cm) / np.maximum(cm.sum(0)+cm.sum(1), 1)))

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

class FoldScaler:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, values):
        if self.kind == 'standard':
            self.scaler = StandardScaler().fit(values)
        else:
            self.scaler = QuantileTransformer(n_quantiles=min(1000,len(values)),
                output_distribution='normal', random_state=SEED,
                subsample=max(100000, len(values))).fit(values)
        return self

    def transform(self, values):
        return self.scaler.transform(values).astype(np.float32)

    def export(self):
        if self.kind == 'standard':
            return dict(kind=self.kind, mean=self.scaler.mean_.tolist(), scale=self.scaler.scale_.tolist())
        return dict(kind=self.kind, quantiles=self.scaler.quantiles_.tolist(),
                    references=self.scaler.references_.tolist())

    @classmethod
    def restore(cls, state):
        obj = cls(state['kind'])
        if obj.kind == 'standard':
            obj.scaler = StandardScaler()
            obj.scaler.mean_ = np.array(state['mean'])
            obj.scaler.scale_ = np.array(state['scale'])
            obj.scaler.var_ = obj.scaler.scale_**2
        else:
            obj.scaler = QuantileTransformer(output_distribution='normal', random_state=SEED)
            obj.scaler.quantiles_ = np.array(state['quantiles'])
            obj.scaler.references_ = np.array(state['references'])
            obj.scaler.n_quantiles_ = len(obj.scaler.references_)
        obj.scaler.n_features_in_ = 30
        return obj

class CosineInput(nn.Module):
    def __init__(self, d, sigma):
        super().__init__()
        self.frequency = nn.Parameter(torch.randn(30,d-1)*sigma)
        self.phase = nn.Parameter(torch.zeros(30,d-1))
        self.alpha = nn.Parameter(torch.zeros(30,d))
        self.beta = nn.Parameter(torch.zeros(30,d))

    def forward(self,x):
        waves = torch.cos(x.unsqueeze(-1)*self.frequency+self.phase)
        values = torch.cat([x.unsqueeze(-1),waves],dim=-1)
        return (self.alpha*values+self.beta).flatten(1)

class SharedLinear(nn.Module):
    def __init__(self,din,dout,k,first=False,nonzero_bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(dout,din))
        nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
        self.r = nn.Parameter(torch.ones(k,din))
        self.s = nn.Parameter(torch.ones(k,dout))
        self.bias = nn.Parameter(torch.zeros(k,dout))
        if first:
            with torch.no_grad():
                self.r.normal_(0,1)
        # Kosinüs girişinin alpha=0 başlangıcıyla sıfır bias + ReLU birlikte
        # bütün gizli yolu kapatmamalı. İlk katmanda küçük, üye bazlı bias kullan.
        if nonzero_bias:
            nn.init.uniform_(self.bias,-1/math.sqrt(din),1/math.sqrt(din))

    def forward(self,x):
        return nn.functional.linear(x*self.r,self.weight)*self.s+self.bias

class ModernMLP(nn.Module):
    def __init__(self,cfg):
        super().__init__()
        self.k = cfg['members']
        self.embedding = CosineInput(cfg['embedding'],cfg['sigma']) if cfg['embedding'] else nn.Identity()
        d = 30*(cfg['embedding'] or 1)
        self.backbone = nn.ModuleList()
        self.dropouts = nn.ModuleList()
        self.activation = nn.ReLU() if cfg['activation']=='relu' else nn.SiLU()
        for i in range(cfg['depth']):
            layer = (SharedLinear(d,cfg['width'],self.k,first=(i==0),
                     nonzero_bias=(i==0 and cfg.get('embedding_bias_init')=='uniform')) if self.k>1 else
                     nn.Linear(d,cfg['width']))
            self.backbone.append(layer)
            self.dropouts.append(nn.Dropout(cfg['dropout']))
            d = cfg['width']
        if self.k == 1:
            self.head = nn.Linear(d,6)
        else:
            self.head_weight = nn.Parameter(torch.empty(self.k,d,6))
            self.head_bias = nn.Parameter(torch.zeros(self.k,6))
            for k in range(self.k):
                nn.init.kaiming_uniform_(self.head_weight[k].T,a=math.sqrt(5))

    def forward(self,x):
        h = self.embedding(x)
        if self.k>1:
            h = h[:,None,:].expand(-1,self.k,-1)
        for layer,drop in zip(self.backbone,self.dropouts):
            h = drop(self.activation(layer(h)))
        if self.k==1:
            return self.head(h)
        return torch.einsum('bkd,kdc->bkc',h,self.head_weight)+self.head_bias

class LocalMuon(torch.optim.Optimizer):
    def __init__(self,params,lr,weight_decay=0.0):
        super().__init__(params,dict(lr=lr,weight_decay=weight_decay,momentum=0.95))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state['velocity'] = torch.zeros_like(p)
                velocity = state['velocity']
                velocity.mul_(group['momentum']).add_(p.grad,alpha=1-group['momentum'])
                direction = p.grad*(1-group['momentum'])+velocity*group['momentum']
                transposed = direction.shape[0]>direction.shape[1]
                z = direction.T if transposed else direction
                z = z.float()/(z.float().norm()+1e-7)
                for _ in range(5):
                    gram = z@z.T
                    z = 3.4445*z+(-4.7750*gram+2.0315*(gram@gram))@z
                update = z.T if transposed else z
                update = update*math.sqrt(max(1,p.shape[0]/p.shape[1]))
                p.mul_(1-group['lr']*group['weight_decay'])
                p.add_(update.to(p.dtype),alpha=-group['lr'])

def objective(logits, targets, class_weight, cfg):
    if logits.ndim==3:
        flat=logits.reshape(-1,6)
        labels=targets[:,None].expand(-1,logits.shape[1]).reshape(-1)
        p=logits.softmax(-1).mean(1)
    else:
        flat,labels=logits,targets
        p=logits.softmax(-1)
    if cfg.get('focal',0):
        ce=nn.functional.cross_entropy(flat,labels,weight=class_weight,label_smoothing=cfg['smoothing'],reduction='none')
        ce=ce*(1-flat.softmax(-1).gather(1,labels[:,None]).squeeze(1)).clamp_min(cfg.get('focal_floor',1e-6)).pow(cfg['focal'])
        ce=ce.sum()/class_weight[labels].sum()
    else:ce=nn.functional.cross_entropy(flat,labels,weight=class_weight,label_smoothing=cfg['smoothing'])
    if cfg['soft_f1']:
        truth=nn.functional.one_hot(targets,6).float()
        f1=(2*(p*truth).sum(0)+1e-6)/(p.sum(0)+truth.sum(0)+1e-6)
        ce=ce+cfg['soft_f1']*(1-f1.mean())
    return ce

def choose_mixture(preds,labels):
    names=list(preds)
    first=max(names,key=lambda n:macro_f1(labels,preds[n]))
    weights={first:1.0}; current=preds[first].copy(); best=macro_f1(labels,current)
    for _ in range(2):
        options=[]
        for name in names:
            if name in weights:
                continue
            for alpha in [.1,.25,.5]:
                p=(1-alpha)*current+alpha*preds[name]
                options.append((macro_f1(labels,p),name,alpha,p))
        if not options:
            break
        value,name,alpha,p=max(options,key=lambda x:x[0])
        if value<best+.0005:
            break
        weights={n:w*(1-alpha) for n,w in weights.items()}
        weights[name]=alpha;current=p;best=value
    return weights,current

def fit_bias(p,labels):
    logp=np.log(np.clip(p,1e-8,1))
    bias=np.zeros(6)
    best=macro_f1(labels,p)
    for step in [.05,.025]:
        for k in range(6):
            candidates=[]
            for delta in [-step,0,step]:
                b=bias.copy();b[k]=np.clip(b[k]+delta,-.15,.15);b-=b.mean()
                probs=np.exp(logp+b)
                criterion=macro_f1(labels,probs)-.01*np.mean(b*b)
                candidates.append((criterion,b))
            value,b=max(candidates,key=lambda x:x[0])
            if value>best+1e-7:
                bias=b;best=value
    return bias

def apply_bias(p,bias):
    v=np.log(np.clip(p,1e-8,1))+np.asarray(bias)
    v-=v.max(1,keepdims=True)
    v=np.exp(v)
    return v/v.sum(1,keepdims=True)

class V11Scaler:
    def __init__(self,kind):self.kind=kind
    def fit(self,x):
        if self.kind in ['standard','quantile']:
            self.inner=FoldScaler(self.kind).fit(x)
        else:
            q=np.quantile(np.asarray(x,dtype=np.float64),[0,.25,.5,.75,1],axis=0)
            self.center=q[2]
            self.scale=np.where(q[3]>q[1],q[3]-q[1],np.where(q[4]>q[0],(q[4]-q[0])/2,1.))
        return self
    def transform(self,x):
        if self.kind in ['standard','quantile']:return self.inner.transform(x)
        z=(x-self.center)/self.scale
        return (z/np.sqrt(1+(z/3)**2)).astype(np.float32)
    def export(self):
        if self.kind in ['standard','quantile']:return self.inner.export()
        return dict(kind=self.kind,center=self.center.tolist(),scale=self.scale.tolist())
    @classmethod
    def restore(cls,state):
        obj=cls(state['kind'])
        if obj.kind in ['standard','quantile']:obj.inner=FoldScaler.restore(state)
        else:obj.center=np.array(state['center']);obj.scale=np.array(state['scale'])
        return obj

class DecorrelatedMLP(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        if cfg.get('learn_rotation',False):self.rotation=nn.Parameter(torch.eye(30))
        else:self.register_buffer('rotation',torch.eye(30))
        self.core=ModernMLP(cfg)
    @torch.no_grad()
    def initialize(self,raw,scaled,labels,seed):
        # Bu sabit giriş katmanı, yalnız ilgili öğrenme kümesinden kurulur.
        z=np.asarray(scaled,dtype=np.float64)
        covariance=np.cov(z,rowvar=False)
        eigen,vectors=np.linalg.eigh(covariance)
        strength=self.cfg.get('whiten',0.)
        if self.cfg.get('rotate',False):
            matrix=vectors[:,::-1].copy()
        elif strength:
            floor=self.cfg.get('whiten_floor',.05)
            matrix=(vectors*np.maximum(eigen,floor)**(-strength))@vectors.T
        else:matrix=np.eye(30)
        self.rotation.copy_(torch.tensor(matrix,dtype=torch.float32,device=self.rotation.device))
    def forward(self,x):return self.core(x@self.rotation)

@torch.inference_mode()
def v11_predict(model,values):
    model.eval();result=[]
    for start in range(0,len(values),1024):
        logits=model(torch.as_tensor(values[start:start+1024],dtype=torch.float32,device=DEVICE))
        p=logits.softmax(-1)
        if p.ndim==3:p=p.mean(1)
        result.append(p.cpu().numpy())
    return np.concatenate(result)

def make_v11_model(cfg):
    if cfg['arch']=='legacy':return ModernMLP(cfg)
    if cfg['arch']=='decor':return DecorrelatedMLP(cfg)
    raise ValueError('Desteklenmeyen ağ: '+cfg['arch'])

def v11_optimizers(model,cfg):
    if cfg.get('optimizer')=='adamw_all':
        hidden=[l.weight for l in model.core.backbone];ids={id(p) for p in hidden}
        return [torch.optim.AdamW([dict(params=hidden,weight_decay=cfg['wd']),dict(params=[p for p in model.parameters() if id(p) not in ids],weight_decay=0.)],lr=cfg['lr'])]
    if cfg['arch']=='real':
        groups=[]
        for name,p in model.named_parameters():
            factor=6. if name=='input_scale' else .1 if (name.startswith('embedding.') or name.startswith('alphas.') or name.endswith('.bias')) else 1.
            decay=0. if name.endswith('.bias') else cfg['wd']
            groups.append(dict(params=[p],lr=cfg['lr']*factor,base_lr=cfg['lr']*factor,
                               weight_decay=decay,base_wd=decay))
        return [torch.optim.AdamW(groups,betas=(.9,.95))]
    core=model.core if hasattr(model,'core') else model
    hidden=[layer.weight for layer in core.backbone]
    ids={id(p) for p in hidden}
    other=[p for p in model.parameters() if id(p) not in ids]
    return [LocalMuon(hidden,cfg['muon_lr'],cfg['wd']),
            torch.optim.AdamW(other,lr=cfg['lr'],weight_decay=0.)]

def v11_schedule(opts,model,cfg,progress):
    if cfg.get('schedule')=='late_decay':
        epoch=progress*cfg['epochs']
        factor=2**(-max(0.,epoch-cfg.get('decay_start',100))/cfg.get('half_life',60))
        for index,opt in enumerate(opts):
            for group in opt.param_groups:
                group['lr']=(cfg['muon_lr'] if index==0 and cfg['optimizer']=='muon' else cfg['lr'])*factor

# %% [markdown]
# ## Kendi sabit-epoch eğitim kodumuz
# V19 referans karışımı ve yeni residual aile PLAN ile açıkça belirlenir.
# Kendi matris optimizer ımız Muon, diğer parametreler AdamW kullanır.

# %%
"""Own V4 training refinements: SAM/MoMuSAM-inspired perturbation, averaging, robust loss.
Not the official MuSAM implementation: hidden matrices use our existing Nesterov
LocalMuon; remaining parameters use AdamW, with our existing clipping and schedule.
"""

def v21_objective(logits,labels,class_weight,cfg):
    loss=objective(logits,labels,class_weight,cfg)
    mix=cfg.get('robust_mix',0.)
    if mix:
        flat=logits.reshape(-1,6)
        target=labels[:,None].expand(-1,logits.shape[1]).reshape(-1) if logits.ndim==3 else labels
        logp=flat.log_softmax(-1).gather(1,target[:,None]).squeeze(1)
        q=cfg.get('gce_q',.3)
        robust=-torch.expm1(q*logp)/q
        robust=(robust*class_weight[target]).sum()/class_weight[target].sum()
        loss=(1-mix)*loss+mix*robust
    return loss

def v21_step(model,opts,xb,labels,weights,cfg):
    for opt in opts:opt.zero_grad(set_to_none=True)
    rho=cfg.get('sharpness_rho',0.)
    mode=cfg.get('sharpness_mode','none')
    matrices=list(opts[0].param_groups[0]['params']) if rho else []
    originals=[]
    if rho and mode=='sam':
        cpu_rng=torch.get_rng_state();cuda_rng=torch.cuda.get_rng_state_all() if DEVICE.type=='cuda' else []
        clean=v21_objective(model(xb),labels,weights,cfg)
        assert torch.isfinite(clean)
        clean.backward()
        with torch.no_grad():
            for p in matrices:
                assert p.grad is not None
                originals.append((p,p.detach().clone()))
                p.add_(p.grad,alpha=rho/(float(p.grad.norm())+1e-12))
        for opt in opts:opt.zero_grad(set_to_none=True)
        # Same dropout masks in clean and perturbed evaluations.
        torch.set_rng_state(cpu_rng)
        if DEVICE.type=='cuda':torch.cuda.set_rng_state_all(cuda_rng)
    elif rho and mode=='momentum':
        with torch.no_grad():
            for p in matrices:
                velocity=opts[0].state.get(p,{}).get('velocity')
                if velocity is not None:
                    originals.append((p,p.detach().clone()))
                    p.add_(velocity,alpha=rho/(float(velocity.norm())+1e-12))
    try:
        loss=v21_objective(model(xb),labels,weights,cfg)
        assert torch.isfinite(loss)
        loss.backward()
    finally:
        # Restore exactly, avoiding accumulating roundoff from subtracting offsets.
        with torch.no_grad():
            for p,old in originals:p.copy_(old)
    if cfg.get('clip',5):nn.utils.clip_grad_norm_(model.parameters(),cfg.get('clip',5))
    for opt in opts:opt.step()
    return float(loss.detach())

def v21_train(cfg,ti,vi,seed,tag,fixed_epochs=None):
    assert fixed_epochs is not None and len(vi)==0,'V21 fixed-epoch fitting never reads selection labels'
    description=dict(version='v21.0',train_hash=TRAIN_HASH,cfg=cfg,seed=seed,
                     ti=np.asarray(ti).tolist(),vi=[],epochs=fixed_epochs)
    key=hashlib.sha256(json.dumps(description,sort_keys=True).encode()).hexdigest()
    dest=OUT/'checkpoints'/f'{tag}.pt'
    if dest.exists():
        cp=torch.load(dest,map_location='cpu',weights_only=True)
        if cp['key']==key:
            m=make_v11_model(cfg).to(DEVICE);m.load_state_dict(cp['state_dict'])
            print('CACHE',tag,cp['epoch'],flush=True)
            return m,V11Scaler.restore(cp['scaler']),cp['epoch']
    if os.environ.get('YSA_V21_CACHE_ONLY')=='1':raise RuntimeError('Cache-only: missing or mismatched '+tag)
    seed_all(seed);started=time.monotonic()
    scaler=V11Scaler(cfg['scaler']).fit(X[ti]);scaled=scaler.transform(X[ti])
    xt=torch.as_tensor(scaled,device=DEVICE);yt=torch.as_tensor(y[ti],device=DEVICE)
    m=make_v11_model(cfg).to(DEVICE)
    if hasattr(m,'initialize'):m.initialize(X[ti],scaled,y[ti],seed)
    opts=v11_optimizers(m,cfg)
    assigned=[id(p) for opt in opts for group in opt.param_groups for p in group['params']]
    assert len(assigned)==len(set(assigned)) and set(assigned)=={id(p) for p in m.parameters()}
    count=np.bincount(y[ti],minlength=6).astype(float);w=count**(-cfg['power']);w/=w.mean()
    weights=torch.as_tensor(w,dtype=torch.float32,device=DEVICE)
    averaged=copy.deepcopy(m).eval() if cfg.get('swa_start',0) or cfg.get('ema_epoch',0) else None
    averaged_count=0;history=[];nbatches=math.ceil(len(ti)/cfg['batch'])
    for epoch in range(1,fixed_epochs+1):
        m.train();total=0.
        for bi,ids in enumerate(torch.randperm(len(ti),device=DEVICE).split(cfg['batch'])):
            if len(ids)<2:continue
            progress=((epoch-1)+bi/nbatches)/cfg['epochs'];v11_schedule(opts,m,cfg,progress)
            total+=v21_step(m,opts,xt[ids],yt[ids],weights,cfg)*len(ids)
        if averaged is not None and epoch>=cfg.get('swa_start',1):
            averaged_count+=1
            with torch.no_grad():
                for avg,p in zip(averaged.parameters(),m.parameters()):
                    if averaged_count==1:avg.copy_(p)
                    elif cfg.get('ema_epoch',0):avg.mul_(cfg['ema_epoch']).add_(p,alpha=1-cfg['ema_epoch'])
                    else:avg.add_(p-avg,alpha=1/averaged_count)
                for avg,p in zip(averaged.buffers(),m.buffers()):avg.copy_(p)
        history.append(dict(epoch=epoch,train_loss=total/len(ti),averaged_count=averaged_count))
        if time.monotonic()>=globals().get('STOP_AT',float('inf')):
            torch.save(dict(incomplete=True,config=cfg,epoch=epoch,state_dict=m.state_dict(),history=history),dest.with_suffix('.interrupted.pt'))
            raise BudgetStop(tag)
        if epoch%64==0:print(tag,epoch,round(history[-1]['train_loss'],5),flush=True)
    if averaged_count:m.load_state_dict(averaged.state_dict())
    m.eval()
    cp=dict(key=key,state_dict={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},
            scaler=scaler.export(),config=cfg,seed=seed,epoch=fixed_epochs,features=FEATURES,train_hash=TRAIN_HASH,
            train_indices=np.asarray(ti).tolist(),val_indices=[],history=history,averaged_count=averaged_count,
            training_device=str(DEVICE),seconds=time.monotonic()-started)
    temp=dest.with_suffix('.complete.tmp');torch.save(cp,temp);os.replace(temp,dest)
    pd.DataFrame(history).to_csv(OUT/f'{tag}_history.csv',index=False)
    print('DONE',tag,'epoch',fixed_epochs,'seconds',round(cp['seconds'],1),flush=True)
    return m,scaler,fixed_epochs


# %% [markdown]
# ## V15 residual topluluğu ve yeni uyarlamalar
# Kendi uyarlamalarımız; hazır model veya dış ağırlık yoktur.

# %%
"""Own numerical-embedding / residual / gated MLP variants, executed after V11 definitions.
Inspired by numerical embeddings, TabM, and 2026 optimizer/PLE research;
not an official reproduction. No GBDT breakpoint fitting, pretrained weights or outside data.
"""

class V15HingeEmbedding(nn.Module):
    def __init__(self,d,bins,dropout):
        super().__init__();self.bins=bins;self.dropout=dropout
        self.register_buffer('knots',torch.zeros(30,bins))
        self.weight=nn.Parameter(torch.randn(30,bins+1,d)/math.sqrt(bins+1))
        self.bias=nn.Parameter(torch.zeros(30,d))
    @torch.no_grad()
    def initialize(self,x):
        q=torch.linspace(.02,.98,self.bins,device=x.device)
        self.knots.copy_(torch.quantile(x,q,dim=0).T)
    def forward(self,x):
        x=x.clamp(-10,10)
        hinge=(x.unsqueeze(-1)-self.knots).relu()-(-self.knots).relu()
        if self.training and self.dropout:
            hinge=nn.functional.dropout(hinge,p=self.dropout,training=True)
        features=torch.cat([x.unsqueeze(-1),hinge/math.sqrt(self.bins)],dim=-1)
        return (torch.einsum('bfi,fid->bfd',features,self.weight)+self.bias).flatten(1)

class V15PeriodicEmbedding(nn.Module):
    def __init__(self,d,sigma):
        super().__init__();n=max(2,d//2)
        self.frequency=nn.Parameter(torch.randn(30,n)*sigma)
        self.weight=nn.Parameter(torch.randn(30,1+2*n,d)/math.sqrt(1+2*n))
        self.bias=nn.Parameter(torch.zeros(30,d))
    def forward(self,x):
        a=2*math.pi*x.unsqueeze(-1)*self.frequency
        features=torch.cat([x.unsqueeze(-1),a.sin(),a.cos()],dim=-1)
        return (torch.einsum('bfi,fid->bfd',features,self.weight)+self.bias).flatten(1)

class V15Core(ModernMLP):
    def __init__(self,cfg):
        super().__init__(cfg);self.cfg=cfg
        if cfg['num_embedding']=='hinge':
            self.embedding=V15HingeEmbedding(cfg['embedding'],cfg['bins'],cfg.get('breakpoint_dropout',0.))
        elif cfg['num_embedding']=='periodic':
            self.embedding=V15PeriodicEmbedding(cfg['embedding'],cfg['sigma'])
        if cfg.get('glu',False):
            self.backbone=nn.ModuleList([
                SharedLinear(30*cfg['embedding'] if i==0 else cfg['width'],2*cfg['width'],self.k,
                             first=i==0,nonzero_bias=i==0)
                for i in range(cfg['depth'])])
        self.norms=nn.ModuleList([nn.LayerNorm(cfg['width']) for _ in range(cfg['depth'])]) if cfg.get('layernorm',False) else None
    def forward(self,x):
        h=self.embedding(x)
        if self.k>1:h=h[:,None,:].expand(-1,self.k,-1)
        for i,(layer,drop) in enumerate(zip(self.backbone,self.dropouts)):
            z=layer(h)
            if self.cfg.get('glu',False):
                value,gate=z.chunk(2,dim=-1);z=nn.functional.silu(value)*gate.sigmoid()
            else:z=self.activation(z)
            z=drop(z)
            if self.norms is not None:z=self.norms[i](z)
            h=h+z/math.sqrt(self.cfg['depth']-1) if i>0 and self.cfg.get('residual',False) else z
        if self.k==1:return self.head(h)
        return torch.einsum('bkd,kdc->bkc',h,self.head_weight)+self.head_bias

class V15Network(nn.Module):
    def __init__(self,cfg):
        super().__init__();self.cfg=cfg
        if cfg.get('learn_rotation',False):self.rotation=nn.Parameter(torch.eye(30))
        else:self.register_buffer('rotation',torch.eye(30))
        self.core=V15Core(cfg)
        self.gate=nn.Linear(30,cfg['members']) if cfg.get('gated',False) else None
        if self.gate is not None:
            nn.init.zeros_(self.gate.weight);nn.init.zeros_(self.gate.bias)
    @torch.no_grad()
    def initialize(self,raw,scaled,labels,seed):
        z=np.asarray(scaled,dtype=np.float64)
        eigen,vectors=np.linalg.eigh(np.cov(z,rowvar=False))
        matrix=(vectors*np.maximum(eigen,.05)**(-self.cfg.get('whiten',0.)))@vectors.T
        self.rotation.copy_(torch.as_tensor(matrix,dtype=torch.float32,device=self.rotation.device))
        if hasattr(self.core.embedding,'initialize'):
            self.core.embedding.initialize(torch.as_tensor(scaled,device=self.rotation.device)@self.rotation)
    def forward(self,x):
        z=x@self.rotation;logits=self.core(z)
        if self.gate is None:return logits
        mixing=self.gate(z).softmax(-1)
        # Return normalized log probabilities; cross_entropy works on these too.
        return torch.logsumexp(logits.log_softmax(-1)+mixing.clamp_min(1e-8).log().unsqueeze(-1),dim=1)

V15_BASE_MAKE=make_v11_model
def make_v11_model(cfg):
    return V15Network(cfg) if cfg['arch']=='v15' else V15_BASE_MAKE(cfg)


"""Own refinements of the Kaggle-tested V15 residual ensemble; no external weights."""

class V21AdapterLinear(SharedLinear):
    def __init__(self,base,rank):
        nn.Module.__init__(self)
        self.weight=base.weight;self.r=base.r;self.s=base.s;self.bias=base.bias
        k,din=self.r.shape;dout=self.s.shape[1]
        self.down=nn.Parameter(torch.randn(k,din,rank)/math.sqrt(din))
        self.up=nn.Parameter(torch.zeros(k,rank,dout))
    def forward(self,x):
        return super().forward(x)+torch.einsum('bkr,kro->bko',torch.einsum('bki,kir->bkr',x,self.down),self.up)

class V21Core(V15Core):
    def __init__(self,cfg):
        super().__init__(cfg)
        if cfg.get('adapter_rank',0):
            self.backbone=nn.ModuleList([V21AdapterLinear(layer,cfg['adapter_rank']) for layer in self.backbone])
        if cfg.get('learn_residual_scale',False):
            self.residual_logits=nn.Parameter(torch.full((cfg['depth']-1,),math.log((1/math.sqrt(cfg['depth']-1))/(2-1/math.sqrt(cfg['depth']-1)))))
    def forward(self,x):
        h=self.embedding(x)
        if self.k>1:h=h[:,None,:].expand(-1,self.k,-1)
        for i,(layer,drop) in enumerate(zip(self.backbone,self.dropouts)):
            z=drop(self.activation(layer(h)))
            if i and self.cfg.get('residual',False):
                probability=self.cfg.get('drop_path',0.)
                if self.training and probability:
                    keep=(torch.rand((*z.shape[:-1],1),device=z.device)>=probability).to(z.dtype)
                    z=z*keep/(1-probability)
                if self.cfg.get('learn_residual_scale',False):z=z*(2*self.residual_logits[i-1].sigmoid())
                elif 'residual_scale' in self.cfg:z=z*self.cfg['residual_scale']
                else:z=z/math.sqrt(self.cfg['depth']-1)
                h=h+z
            else:h=z
        return torch.einsum('bkd,kdc->bkc',h,self.head_weight)+self.head_bias

class V21Network(V15Network):
    def __init__(self,cfg):
        nn.Module.__init__(self);self.cfg=cfg;self.register_buffer('rotation',torch.eye(30))
        self.core=V21Core(cfg);self.gate=None
    def forward(self,x):
        if self.training and self.cfg.get('input_noise',0):x=x+self.cfg['input_noise']*torch.randn_like(x)
        return super().forward(x)

V21_BASE_MAKE=make_v11_model
V21_BASE_OBJECTIVE=objective
V21_BASE_SCHEDULE=v11_schedule
def make_v11_model(cfg):
    return V21Network(cfg) if cfg['arch']=='v21' else V21_BASE_MAKE(cfg)
def objective(logits,labels,weights,cfg):
    loss=V21_BASE_OBJECTIVE(logits,labels,weights,cfg)
    strength=cfg.get('ensemble_nll',0.)
    if strength:
        p=logits.softmax(-1).mean(1)
        nll=-p[torch.arange(len(labels),device=labels.device),labels].clamp_min(1e-8).log()
        ensemble_loss=(nll*weights[labels]).sum()/weights[labels].sum()
        loss=(1-strength)*loss+strength*ensemble_loss
    return loss
def v11_schedule(opts,model,cfg,progress):
    if cfg.get('schedule')=='v21_cosine':
        warm=cfg.get('warmup_epochs',5)/cfg['epochs']
        factor=max(.02,progress/warm) if progress<warm else .1+.9*.5*(1+math.cos(math.pi*min(1.,(progress-warm)/(1-warm))))
        for i,opt in enumerate(opts):
            for group in opt.param_groups:group['lr']=(cfg['muon_lr'] if i==0 else cfg['lr'])*factor
    else:V21_BASE_SCHEDULE(opts,model,cfg,progress)


# %% [markdown]
# ## Sabit seçilmiş plan
# Yerel kontroller geçmiş araştırmalarda ve seçimde kullanıldı; bağımsız test değildir.
# V19 kullanıcı bildirimli Kaggle 0.85322. V21 Kaggle skoru bilinmiyor.

# %%
PLAN={'status': 'experimental',
 'is_experimental': True,
 'upgrade_supported': False,
 'leaf_weights': {'legacy_30_tabm_lowfreq_muon': 0.3375,
                  'legacy_32_lowfreq_quantile': 0.1125,
                  'legacy_35_lowfreq_slow': 0.05,
                  '20_partial_smooth': 0.125,
                  'v15_14': 0.1875,
                  'v21_00': 0.1875},
 'epochs': {'legacy_30_tabm_lowfreq_muon': 149,
            'legacy_32_lowfreq_quantile': 35,
            'legacy_35_lowfreq_slow': 77,
            '20_partial_smooth': 147,
            'v15_14': 147,
            'v21_00': 147},
 'configs': {'legacy_30_tabm_lowfreq_muon': {'width': 192,
                                             'depth': 3,
                                             'dropout': 0.1,
                                             'embedding': 8,
                                             'sigma': 0.1,
                                             'members': 16,
                                             'activation': 'relu',
                                             'optimizer': 'muon',
                                             'lr': 0.0005,
                                             'muon_lr': 0.01,
                                             'wd': 0.001,
                                             'batch': 512,
                                             'power': 0.25,
                                             'smoothing': 0.0,
                                             'soft_f1': 0.0,
                                             'ema': 0.0,
                                             'noise': 0.0,
                                             'scaler': 'standard',
                                             'cosine_lr': False,
                                             'epochs': 260,
                                             'patience': 35,
                                             'name': 'legacy_30_tabm_lowfreq_muon',
                                             'embedding_bias_init': 'uniform',
                                             'arch': 'legacy',
                                             'source_name': '30_tabm_lowfreq_muon'},
             'legacy_32_lowfreq_quantile': {'width': 256,
                                            'depth': 3,
                                            'dropout': 0.1,
                                            'embedding': 16,
                                            'sigma': 0.1,
                                            'members': 1,
                                            'activation': 'relu',
                                            'optimizer': 'muon',
                                            'lr': 0.0005,
                                            'muon_lr': 0.01,
                                            'wd': 0.001,
                                            'batch': 512,
                                            'power': 0.25,
                                            'smoothing': 0.0,
                                            'soft_f1': 0.0,
                                            'ema': 0.0,
                                            'noise': 0.0,
                                            'scaler': 'quantile',
                                            'cosine_lr': False,
                                            'epochs': 260,
                                            'patience': 35,
                                            'name': 'legacy_32_lowfreq_quantile',
                                            'arch': 'legacy',
                                            'source_name': '32_lowfreq_quantile'},
             'legacy_35_lowfreq_slow': {'width': 256,
                                        'depth': 3,
                                        'dropout': 0.1,
                                        'embedding': 16,
                                        'sigma': 0.1,
                                        'members': 1,
                                        'activation': 'relu',
                                        'optimizer': 'muon',
                                        'lr': 0.0003,
                                        'muon_lr': 0.003,
                                        'wd': 0.001,
                                        'batch': 512,
                                        'power': 0.25,
                                        'smoothing': 0.0,
                                        'soft_f1': 0.0,
                                        'ema': 0.0,
                                        'noise': 0.0,
                                        'scaler': 'standard',
                                        'cosine_lr': False,
                                        'epochs': 260,
                                        'patience': 35,
                                        'name': 'legacy_35_lowfreq_slow',
                                        'arch': 'legacy',
                                        'source_name': '35_lowfreq_slow'},
             '20_partial_smooth': {'arch': 'decor',
                                   'width': 192,
                                   'depth': 3,
                                   'dropout': 0.1,
                                   'embedding': 8,
                                   'sigma': 0.1,
                                   'members': 16,
                                   'activation': 'relu',
                                   'optimizer': 'muon',
                                   'lr': 0.0005,
                                   'muon_lr': 0.01,
                                   'wd': 0.001,
                                   'batch': 512,
                                   'power': 0.25,
                                   'smoothing': 0.05,
                                   'soft_f1': 0.0,
                                   'epochs': 260,
                                   'patience': 35,
                                   'scaler': 'standard',
                                   'embedding_bias_init': 'uniform',
                                   'schedule': 'constant',
                                   'clip': 5,
                                   'name': '20_partial_smooth',
                                   'whiten': 0.25},
             'v15_14': {'arch': 'v15',
                        'width': 192,
                        'depth': 3,
                        'dropout': 0.1,
                        'embedding': 8,
                        'sigma': 0.1,
                        'members': 16,
                        'activation': 'relu',
                        'optimizer': 'muon',
                        'lr': 0.0007,
                        'muon_lr': 0.008,
                        'wd': 0.0003,
                        'batch': 512,
                        'power': 0.25,
                        'smoothing': 0.02,
                        'soft_f1': 0.15,
                        'epochs': 260,
                        'patience': 35,
                        'scaler': 'standard',
                        'embedding_bias_init': 'uniform',
                        'schedule': 'constant',
                        'clip': 5,
                        'name': 'v15_14',
                        'whiten': 0.25,
                        'num_embedding': 'cosine',
                        'bins': 16,
                        'breakpoint_dropout': 0.05,
                        'residual': True,
                        'glu': False,
                        'gated': False,
                        'layernorm': False,
                        'learn_rotation': False},
             'v21_00': {'arch': 'v21',
                        'width': 192,
                        'depth': 3,
                        'dropout': 0.1,
                        'embedding': 8,
                        'sigma': 0.1,
                        'members': 32,
                        'activation': 'relu',
                        'optimizer': 'muon',
                        'lr': 0.0007,
                        'muon_lr': 0.008,
                        'wd': 0.0003,
                        'batch': 512,
                        'power': 0.25,
                        'smoothing': 0.02,
                        'soft_f1': 0.15,
                        'epochs': 260,
                        'patience': 35,
                        'scaler': 'standard',
                        'embedding_bias_init': 'uniform',
                        'schedule': 'constant',
                        'clip': 5,
                        'name': 'v21_00',
                        'whiten': 0.25,
                        'num_embedding': 'cosine',
                        'bins': 16,
                        'breakpoint_dropout': 0.05,
                        'residual': True,
                        'glu': False,
                        'gated': False,
                        'layernorm': False,
                        'learn_rotation': False}},
 'seeds': [7101, 7102, 7103, 7104],
 'bias': [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
 'use_bias': False,
 'evaluation_scope': 'Reused development data, selected adaptively; not a fresh independent test. Exact V15 '
                     'partitions retained, no split seed search.',
 'independent_test_score': False,
 'kaggle_score': None,
 'source_version': 'V21',
 'seed_audit': {'reference_macro_f1': 0.8460688110441482,
                'candidate_macro_f1': 0.8462341256761653,
                'target_reached': False,
                'scope': 'Reused development data, selected adaptively; not a fresh independent test. Exact '
                         'V15 partitions retained, no split seed search.',
                'audit_releases': 1,
                'audit_seed': 274300},
 'screen_acceptance': False,
 'exploration_only': True,
 'reference_user_reported_kaggle': 0.85322,
 'historical_v4_metadata': {'original_protocol_upgrade_supported': False,
                            'original_protocol_crossfit_f1': 0.8475275173946774,
                            'reference_oof_f1': 0.8471394835815594,
                            'conditional_weight_crossfit_f1': 0.848523756050569,
                            'deployed_crossfit_f1': 0.848523756050569,
                            'selected_oof_f1': 0.848523756050569,
                            'source_family_selected_using_all_oof': True,
                            'user_reported_kaggle_v2': 0.84806,
                            'user_reported_kaggle_v3': 0.84741,
                            'component_weights': {'reference': 0.5, '20_partial_smooth': 0.5}}}

# %% [markdown]
# ## Kaggle talimatları
# Settings / Accelerator: GPU. Yarışma veri setini Add Input ile ekle.
# Birden çok train.csv klasörü varsa DATA_DIR'i başta açıkça belirt.
# Run All bütün ağları kendi kodumuzla sıfırdan eğitir; dış ağırlık indirilmez.
# Çıktı /kaggle/working/v21_final/submission.csv.
# Private tut; AI yardımını beyan et ve kodu açıklamayı öğren.

# %%
paths={}
for name in PLAN['leaf_weights']:
    paths[name]=[];cfg=PLAN['configs'][name]
    for seed in PLAN['seeds']:
        tag=f'final_{name}_s{seed}'
        m,s,e=v21_train(cfg,np.arange(len(y)),np.array([],dtype=np.int64),seed,tag,PLAN['epochs'][name])
        paths[name].append(OUT/'checkpoints'/f'{tag}.pt');del m;gc.collect()

# %% [markdown]
# ## Test yalnız ileri geçiş; id özellik değildir

# %%
def v11_export_submission(plan,paths):
    te=pd.read_csv(DATA_DIR/'test.csv');sample=pd.read_csv(DATA_DIR/'sample_submission.csv')
    assert set(te.columns)==set(['id']+FEATURES) and list(sample.columns)==['id','sinif']
    assert len(te)==len(sample)==6000 and te.id.is_unique and sample.id.is_unique
    assert set(te.id)==set(sample.id) and not set(te.id)&set(tr.id)
    test=te[FEATURES].to_numpy(dtype=np.float32);assert np.isfinite(test).all()
    raw=np.zeros((len(te),6),dtype=np.float64);leaves={}
    for name,weight in plan['leaf_weights'].items():
        p=np.zeros_like(raw)
        for path in paths[name]:
            cp=torch.load(path,map_location='cpu',weights_only=True)
            assert cp['train_hash']==TRAIN_HASH and cp['features']==FEATURES
            assert cp['train_indices']==list(range(len(y))) and cp['val_indices']==[]
            m=make_v11_model(cp['config']).to(DEVICE);m.load_state_dict(cp['state_dict'])
            scaler=V11Scaler.restore(cp['scaler'])
            p+=v11_predict(m,scaler.transform(test))/len(paths[name]);del m;gc.collect()
        leaves[name]=p;raw+=weight*p
    final=apply_bias(raw,plan['bias'])
    assert np.isfinite(final).all() and np.allclose(final.sum(1),1,atol=1e-6)
    lookup=pd.Series(final.argmax(1).astype(np.int64),index=te.id)
    sub=sample[['id']].copy();sub['sinif']=sub.id.map(lookup).astype(np.int64)
    assert sub.shape==(6000,2) and sub.id.equals(sample.id) and sub.sinif.between(0,5).all()
    sub.to_csv(OUT/'submission.csv',index=False)
    np.savez(OUT/'test_olasiliklar.npz',final=final,raw=raw,**leaves)
    manifest=dict(plan=plan,torch=str(torch.__version__),sklearn=sklearn.__version__,python=platform.python_version(),
                  input_hash={n:file_hash(DATA_DIR/n) for n in ['train.csv','test.csv','sample_submission.csv']},
                  submission_sha256=file_hash(OUT/'submission.csv'))
    (OUT/'calisma_ozeti.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('YAZILDI',OUT/'submission.csv',manifest['submission_sha256'],flush=True)
v11_export_submission(PLAN,paths)

# %% [markdown]
# ## Literatür ve uyarlama
# [TabM, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1ba41c694834aeef91ae161711d4939-Abstract-Conference.html).
# [Tabular MLP optimizer karşılaştırması, 2026](https://arxiv.org/abs/2604.15297).
# Kendi residual MLP topluluğumuz, üye sayısı ve eğitim düzenlileştirmesi sınanır.
# Resmi TabM uygulaması veya hazır dış ağırlık kullanılmaz.
# PLAN exploration_only=True ise yerel 0.001 kabul kuralı geçilmedi;
# önceden seçilmiş 32-üyeli keşif adayıdır, doğrulanmış yükseltme değildir.
