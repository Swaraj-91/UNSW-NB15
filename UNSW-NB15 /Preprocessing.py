
from __future__ import annotations
import argparse, hashlib, json, os, platform, tempfile, gc
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
from scipy.stats import wasserstein_distance
from threadpoolctl import threadpool_limits
import sklearn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

UNSW_COLUMNS = [
    "srcip", "sport", "dstip", "dsport", "proto", "state", "dur",
    "sbytes", "dbytes", "sttl", "dttl", "sloss", "dloss", "service",
    "sload", "dload", "spkts", "dpkts", "swin", "dwin", "stcpb",
    "dtcpb", "smeansz", "dmeansz", "trans_depth", "res_bdy_len",
    "sjit", "djit", "stime", "ltime", "sintpkt", "dintpkt", "tcprtt",
    "synack", "ackdat", "is_sm_ips_ports", "ct_state_ttl",
    "ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd", "ct_srv_src",
    "ct_srv_dst", "ct_dst_ltm", "ct_src_ltm", "ct_src_dport_ltm",
    "ct_dst_sport_ltm", "ct_dst_src_ltm", "attack_cat", "label",
]

# Retain numeric behavioural features; omit endpoint identity, categorical text,
# timestamps, and labels. This yields 38 features for the original schema.
DROP_FEATURES = {
    "srcip", "sport", "dstip", "dsport", "proto", "state", "service",
    "stime", "ltime", "attack_cat", "label",
}
BEHAVIOR_FEATURES = [column for column in UNSW_COLUMNS if column not in DROP_FEATURES]

ATTACK_CATEGORIES = [
    "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance",
    "Analysis", "Backdoor", "Shellcode", "Worms",
]
ALL_EXPECTED_CLASSES = ["Normal"] + ATTACK_CATEGORIES

CANONICAL_LABELS = {
    "normal": "Normal",
    "generic": "Generic",
    "exploits": "Exploits",
    "fuzzer": "Fuzzers",
    "fuzzers": "Fuzzers",
    "dos": "DoS",
    "reconnaissance": "Reconnaissance",
    "analysis": "Analysis",
    "backdoor": "Backdoor",
    "backdoors": "Backdoor",
    "shellcode": "Shellcode",
    "worm": "Worms",
    "worms": "Worms",
}
CLASS_TO_CODE = {name: idx for idx, name in enumerate(ALL_EXPECTED_CLASSES)}

TASK_ATTACKS = ATTACK_CATEGORIES + ['Generic']
SPLITS = ('train','validation','test')
SOURCE_FILES = [f'UNSW-NB15_{i}.csv' for i in range(1,5)]
CHUNK = 65536
CONTEXT_FEATURES = {'stcpb','dtcpb','sttl','dttl','is_sm_ips_ports','ct_state_ttl',
                    'ct_srv_src','ct_srv_dst','ct_dst_ltm','ct_src_ltm',
                    'ct_src_dport_ltm','ct_dst_sport_ltm','ct_dst_src_ltm'}


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))


def raw_signature(row):
    # Preserve textual fields and compare numeric representations only where appropriate.
    out=[]
    for col,v in zip(UNSW_COLUMNS,row):
        if pd.isna(v): out.append(None); continue
        v=str(v).strip()
        if col not in {'srcip','dstip','proto','state','service','attack_cat'}:
            try: v=float(v)
            except ValueError: pass
        out.append(v)
    return tuple(out)


def hash_rows(a):
    """Conservative 64-bit grouping; equal rows hash together; collisions merge groups."""
    a=np.array(a,copy=True,order='C')
    a[a==0]=0
    a[np.isnan(a)]=np.nan
    return pd.util.hash_pandas_object(pd.DataFrame(a),index=False).to_numpy(np.uint64)


def phase_hash(a):
    a=np.array(a,dtype='<f4',copy=True,order='C')
    first=np.argmax(a!=0,axis=1)
    a[a[np.arange(len(a)),first]<0]*=-1
    return hash_rows(a)


def load_data(directory,features):
    blocks=[]; times=[]; ids=[]; classes=[]; hashes=[]; audit=[]; quality=[]; previous=None
    for fi,name in enumerate(SOURCE_FILES):
        path=directory/name
        initial_digest=digest(path)
        before=0; retained=0; removed=0
        for chunk in pd.read_csv(path,header=None,chunksize=CHUNK,low_memory=False,encoding='utf-8-sig',skip_blank_lines=False):
            if chunk.shape[1]!=49: raise ValueError(f'{name}: expected 49 raw fields')
            if before==0 and str(chunk.iloc[0,0]).strip().lower() in {'srcip','src_ip'}:
                raise ValueError(f'{name}: remove header; original raw files must be headerless')
            source=np.arange(before,before+len(chunk),dtype=np.int64)+fi*10_000_000
            if before+len(chunk)>=10_000_000: raise ValueError('source ID overflow')
            if before==0 and previous is not None and raw_signature(chunk.iloc[0])==previous:
                chunk=chunk.iloc[1:]; source=source[1:]; removed=1
            before+=len(chunk)+(removed if retained==0 else 0)
            if chunk.empty: continue
            previous=raw_signature(chunk.iloc[-1]); chunk.columns=UNSW_COLUMNS
            y=pd.to_numeric(chunk.label,errors='coerce')
            if not y.isin([0,1]).all(): raise ValueError(f'{name}: invalid labels')
            cat=chunk.attack_cat.astype('string').str.strip().str.lower()
            cat=cat.mask(cat.isin(['','-','nan','none']))
            cat=cat.mask(cat.isna() & y.eq(0),'normal').map(CANONICAL_LABELS)
            if cat.isna().any() or not np.array_equal(cat.eq('Normal').to_numpy(),y.eq(0).to_numpy()):
                raise ValueError(f'{name}: unknown/inconsistent categories')
            t=pd.to_numeric(chunk.stime,errors='coerce').to_numpy(np.float64)
            if not np.isfinite(t).all() or not np.all(t==np.floor(t)) or (t<=0).any():
                raise ValueError(f'{name}: invalid UNIX seconds')
            a=chunk[features].apply(pd.to_numeric,errors='coerce').to_numpy(dtype='<f8',copy=True)
            for j,f in enumerate(features):
                quality.append((name,f,len(a),int(np.isnan(a[:,j]).sum()),int(np.isinf(a[:,j]).sum()),int((np.isfinite(a[:,j]) & (a[:,j]<0)).sum())))
            a[~np.isfinite(a)]=np.nan
            hashes.append(hash_rows(a)); blocks.append(a); times.append(t.astype(np.int64)); ids.append(source)
            classes.append(cat.map(CLASS_TO_CODE).to_numpy(np.uint8)); retained+=len(a)
        if digest(path)!=initial_digest: raise RuntimeError(f'{name}: source changed while reading')
        audit.append(dict(file=name,source_rows=before,retained=retained,boundary_duplicates_removed=removed,sha256=initial_digest))
        print(f'[LOAD] {name}: {retained:,}; removed boundary copies={removed}',flush=True)
    a=np.concatenate(blocks); del blocks
    t=np.concatenate(times); ids=np.concatenate(ids); cls=np.concatenate(classes); raw=np.concatenate(hashes)
    if len(np.unique(ids))!=len(ids): raise RuntimeError('Duplicate physical IDs')
    q=pd.DataFrame(quality,columns=['source_file','feature','rows','missing_or_non_numeric','infinite','negative_finite']).groupby(['source_file','feature'],as_index=False).sum()
    return a,t,ids,cls,raw,audit,q


def split_raw_groups(raw,seed):
    # SplitMix64 mixer gives fixed group assignment independent of attack labels or row order.
    with np.errstate(over='ignore'):
        h=raw+np.uint64(seed)+np.uint64(0x9E3779B97F4A7C15)
        h=(h^(h>>np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
        h=(h^(h>>np.uint64(27)))*np.uint64(0x94D049BB133111EB)
        h=h^(h>>np.uint64(31))
    u=(h>>np.uint64(11)).astype(np.float64)/(2**53)
    return np.where(u<.70,0,np.where(u<.85,1,2)).astype(np.uint8)


def construct(cls,t,ids,bin_seconds):
    generic=np.flatnonzero(cls==CLASS_TO_CODE['Generic'])
    ordered=generic[np.lexsort((ids[generic],t[generic]))]
    cut=int(t[ordered[int(.8*len(ordered))]])
    if not (np.any(t[generic]<cut) and np.any(t[generic]>=cut)): raise ValueError('Recurrence has no strict time separation')
    # Split the bin containing recurrence cutoff into two cells for EVERY class.
    bins=(t//bin_seconds)*2+(t>=cut).astype(np.int64)
    attacks=[np.flatnonzero(cls==CLASS_TO_CODE[c]) for c in ATTACK_CATEGORIES]
    attacks[0]=generic[t[generic]<cut]; attacks.append(generic[t[generic]>=cut])
    if len(np.unique(np.concatenate(attacks)))!=int((cls!=0).sum()): raise RuntimeError('Attack allocation invalid')
    return attacks,bins,cut


class FrozenTransform:
    def __init__(self,clip,scale_floor,width): self.clip=clip; self.floor=scale_floor; self.width=width
    def fit(self,a):
        v=np.sign(a)*np.log1p(np.abs(a)); self.observed=np.isfinite(v).sum(0)
        if (self.observed==0).any(): raise ValueError('All-missing T1 feature; predeclare a feature ablation or missing policy')
        self.med=np.nanmedian(v,axis=0)
        if self.clip:
            self.lo,self.hi=np.nanquantile(v,[self.clip,1-self.clip],axis=0)
            constant=self.lo==self.hi; self.lo[constant]=-np.inf;self.hi[constant]=np.inf
        else: self.lo=np.full(v.shape[1],-np.inf);self.hi=np.full(v.shape[1],np.inf)
        v=np.where(np.isnan(v),self.med,v); v=np.clip(v,self.lo,self.hi)
        sc=StandardScaler().fit(v);self.mean=sc.mean_;sd=np.sqrt(sc.var_)
        self.scale=np.where(sd==0,1,np.maximum(sd,self.floor));self.constant=sd==0
        self.fit_min=np.min(v,axis=0);self.fit_max=np.max(v,axis=0)
        return self
    def transform(self,a):
        v=np.sign(a)*np.log1p(np.abs(a)); v=np.where(np.isnan(v),self.med,v)
        z=((np.clip(v,self.lo,self.hi)-self.mean)/self.scale).astype('<f4')
        if not np.isfinite(z).all(): raise ValueError('Nonfinite transformed features')
        norm=np.linalg.norm(z.astype(np.float64),axis=1); zero=norm<=1e-12
        x=np.zeros((len(z),self.width),dtype='<f4');x[:,:z.shape[1]]=z/np.where(zero,1,norm)[:,None]
        x[zero]=0; x[zero,-1]=1 # dedicated padded basis state
        return z,x,norm,zero


def make_cells(indices,bins):
    order=np.argsort(bins[indices],kind='stable'); ix=indices[order]; b=bins[ix]
    if not len(ix): return {}
    starts=np.r_[0,np.flatnonzero(b[1:]!=b[:-1])+1,len(b)]
    return {int(b[l]):ix[l:r] for l,r in zip(starts[:-1],starts[1:])}


def take_train(attack,norm_cells,bins,raw,phase,used,cap,rng):
    """One attack and one normal in same cell; unique raw AND phase within task.
    Exclude label-ambiguous training groups using only candidate training rows.
    Normal pool is shared across tasks, but selected physical IDs never reused.
    """
    acells=make_cells(attack,bins)
    normals=np.concatenate([norm_cells[b] for b in acells if b in norm_cells]) if any(b in norm_cells for b in acells) else np.empty(0,np.int64)
    normals=normals[~used[normals]]
    bad_raw=np.intersect1d(raw[attack],raw[normals]);bad_phase=np.intersect1d(phase[attack],phase[normals])
    def clean(ix): return ix[~(np.isin(raw[ix],bad_raw)|np.isin(phase[ix],bad_phase))]
    attack=clean(attack); normals=clean(normals)
    pools={b:rng.permutation(ix) for b,ix in make_cells(normals,bins).items()}
    curs=defaultdict(int); rset=set();pset=set(); out=[]
    for ai in rng.permutation(attack):
        ar,ap=int(raw[ai]),int(phase[ai]); b=int(bins[ai]); pool=pools.get(b)
        if ar in rset or ap in pset or pool is None: continue
        while curs[b]<len(pool):
            ni=int(pool[curs[b]]);curs[b]+=1
            nr,np_=int(raw[ni]),int(phase[ni])
            if nr in rset or np_ in pset or nr==ar or np_==ap: continue
            out.extend((int(ai),ni));rset.update((ar,nr));pset.update((ap,np_));break
        if len(out)==2*cap: break
    if len(out)!=2*cap:
        raise ValueError(f'Only {len(out)//2} distinct matched pairs available for requested {cap}. Use a lower COMMON --cap or revise prespecified feature/time-bin design.')
    out=rng.permutation(np.array(out,dtype=np.int64));return out


def weights(keys):
    _,inv,c=np.unique(keys,return_inverse=True,return_counts=True)
    return (1/c[inv]).astype(np.float64)


def conflicts(keys,y):
    bad=np.intersect1d(keys[y==0],keys[y==1]);return np.isin(keys,bad),len(bad)


def eval_match(attack,norm_cells,bins,phase,forbidden,used,ratio,rng,cap):
    """Phase priority train > val > test, then match available class counts per cell."""
    keep=~np.isin(phase[attack],forbidden); a=attack[keep]; rejected=len(attack)-len(a)
    if cap and len(a)>cap: a=rng.choice(a,cap,replace=False)
    capped=int(keep.sum())-len(a)
    pairs=[]; missing=0
    for b,ai in make_cells(a,bins).items():
        pool=norm_cells.get(b,np.empty(0,np.int64)); pool=pool[~used[pool]]
        pool=pool[~np.isin(phase[pool],forbidden)]
        n=min(len(ai),len(pool)//ratio);missing+=len(ai)-n
        if n:
            ni=rng.choice(pool,n*ratio,replace=False); aa=rng.choice(ai,n,replace=False)
            used[ni]=True; pairs.extend([aa,ni])
    if not pairs: raise ValueError('No matched evaluation rows. Revise split/bin/ratio design, not model results.')
    return rng.permutation(np.concatenate(pairs)),rejected,capped,missing


def make_figures(out,features,cls,attacks,t,cut,counts,arrays):
    f=out/'figures';f.mkdir()
    def save(fig,name):
        fig.tight_layout();fig.savefig(f/(name+'.png'),dpi=200,bbox_inches='tight');fig.savefig(f/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    cc=np.bincount(cls,minlength=10); fig,ax=plt.subplots(figsize=(10,5));ax.bar(ALL_EXPECTED_CLASSES,cc);ax.set_yscale('log');ax.tick_params(axis='x',rotation=35);ax.set_ylabel('Source flows (log scale)');ax.set_title('Original UNSW-NB15 class distribution');save(fig,'01_class_distribution')
    fig,ax=plt.subplots(figsize=(13,3));ax.axis('off');ax.set_xlim(-.5,9.5);ax.set_ylim(0,1)
    for k,c in enumerate(TASK_ATTACKS):
        ax.text(k,.5,f'T{k+1}\nNormal vs\n{c}',ha='center',va='center',fontsize=9,bbox=dict(boxstyle='round',facecolor='#eef3fa' if k==9 else 'white',edgecolor='#456'))
        if k<9:ax.annotate('',(k+.55,.5),(k+.43,.5),arrowprops=dict(arrowstyle='->'))
    ax.set_title('Ten offline binary experiences; T10 = later Generic recurrence');save(fig,'02_ten_tasks')
    fig,ax=plt.subplots(figsize=(11,5));
    for j,s in enumerate(SPLITS):
        sub=counts[counts.split==s].groupby('task').rows.sum().reindex(range(1,11));ax.bar(np.arange(1,11)+(j-1)*.25,sub,.25,label=s)
    ax.set_yscale('log');ax.set_xticks(range(1,11));ax.set_xlabel('Task');ax.set_ylabel('Exported rows (log)');ax.legend();save(fig,'03_split_counts')
    xx=np.concatenate([a['X_train'] for a in arrays]); labels=np.concatenate([np.full(len(a['X_train']),i+1) for i,a in enumerate(arrays)])
    p=PCA(n_components=2).fit(xx);z=p.transform(xx);fig,ax=plt.subplots(figsize=(9,6))
    for i in range(1,11):ax.scatter(*z[labels==i].T,s=9,alpha=.5,label=f'T{i}')
    ax.set_xlabel(f'PC1 ({p.explained_variance_ratio_[0]:.1%})');ax.set_ylabel(f'PC2 ({p.explained_variance_ratio_[1]:.1%})');ax.set_title('Descriptive PCA of selected training amplitudes');ax.legend(ncol=2);save(fig,'04_training_pca')
    fig,ax=plt.subplots(figsize=(10,8));corr=pd.DataFrame(arrays[0]['Z_train'],columns=features).corr();im=ax.imshow(corr,vmin=-1,vmax=1,cmap='coolwarm');ax.set_xticks(range(len(features)),features,rotation=90,fontsize=6);ax.set_yticks(range(len(features)),features,fontsize=6);fig.colorbar(im,ax=ax);ax.set_title('T1 selected training feature correlation');save(fig,'05_feature_correlation')
    g=np.concatenate((t[attacks[0]],t[attacks[9]]));origin=g.min();fig,ax=plt.subplots(figsize=(10,4));ax.hist((g-origin)/86400,bins=80);ax.axvline((cut-origin)/86400,color='black',linestyle='--');ax.set_xlabel('Days since first Generic flow');ax.set_title('Strict timestamp recurrence boundary (not a drift test)');save(fig,'06_generic_recurrence')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('Data'));p.add_argument('--output',type=Path,default=Path('unsw_qcl_v2'))
    p.add_argument('--seed',type=int,default=42);p.add_argument('--cap',type=int,default=100)
    p.add_argument('--qubits',type=int,default=6);p.add_argument('--bin-minutes',type=int,default=1)
    p.add_argument('--eval-normal-ratio',type=int,default=2);p.add_argument('--eval-attack-cap',type=int,default=0,help='Optional prespecified attack cap per task per eval partition; 0 retains all feasible attacks')
    p.add_argument('--clip',type=float,default=0.,help='Symmetric train-only quantile clipping; 0 = none')
    p.add_argument('--scale-floor',type=float,default=.1);p.add_argument('--feature-set',choices=['behavior38','flow-only'],default='behavior38')
    p.add_argument('--no-figures',action='store_true');p.add_argument('--min-eval-groups',type=int,default=15)
    a=p.parse_args();a.input=a.input.resolve();a.output=a.output.resolve()
    features=[f for f in BEHAVIOR_FEATURES if a.feature_set=='behavior38' or f not in CONTEXT_FEATURES]
    width=2**a.qubits if 1<=a.qubits<=10 else 0
    if a.output.exists() or width<=len(features) or a.cap<1 or a.bin_minutes<1 or a.eval_normal_ratio<1 or a.eval_attack_cap<0 or not 0<=a.clip<.5 or a.scale_floor<=0 or not np.isfinite(a.scale_floor) or not 0<=a.seed<2**32 or a.min_eval_groups<1:
        p.error('Use new output directory, valid dimensions/budgets/seed and positive scale floor; reserve one padded amplitude')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=a.output.name+'.build-',dir=a.output.parent) as tmp, threadpool_limits(limits=2):
        tmp=Path(tmp);out=tmp/'release';out.mkdir();rng=np.random.default_rng(a.seed)
        raw_data,t,ids,cls,raw,source,quality=load_data(a.input,features)
        pd.DataFrame(source).to_csv(out/'source_audit.csv',index=False);quality.to_csv(out/'data_quality_audit.csv',index=False)
        pd.DataFrame({'class':ALL_EXPECTED_CLASSES,'rows':np.bincount(cls,minlength=10)}).to_csv(out/'dataset_class_distribution.csv',index=False)
        part=split_raw_groups(raw,a.seed);attacks,bins,cut=construct(cls,t,ids,a.bin_minutes*60)
        normal_cells=[make_cells(np.flatnonzero((cls==0)&(part==s)),bins) for s in range(3)]
        train_candidates=[ix[part[ix]==0] for ix in attacks]
        used=np.zeros(len(t),bool)
        # T1 is selected before fitting. Retry only T1 train candidates if encoding collapses a state.
        model=FrozenTransform(a.clip,a.scale_floor,width)
        for attempt in range(20):
            first=take_train(train_candidates[0],normal_cells[0],bins,raw,raw,used,a.cap,rng)
            model.fit(raw_data[first]);_,x,_,zero=model.transform(raw_data[first])
            if len(np.unique(phase_hash(x)))==len(first): break
        else: raise ValueError('Could not construct distinct T1 states in 20 train-only attempts; change prespecified representation/budget')
        used[first]=True;selected={0:first}
        pd.DataFrame(dict(feature=features,finite_T1=model.observed,median=model.med,mean=model.mean,scale=model.scale,constant_T1=model.constant,clip_lower=model.lo,clip_upper=model.hi)).to_csv(out/'frozen_transform.csv',index=False)
        print('[FIT] Frozen T1 train only; encoding source rows',flush=True)
        X=np.memmap(tmp/'X.bin',mode='w+',dtype='<f4',shape=(len(t),width));Z=np.memmap(tmp/'Z.bin',mode='w+',dtype='<f4',shape=(len(t),len(features)))
        magnitude=np.empty(len(t),np.float64);fallback=np.zeros(len(t),bool);phase=np.empty(len(t),np.uint64)
        for l in range(0,len(t),CHUNK):
            r=min(l+CHUNK,len(t));z,x,n,zero=model.transform(raw_data[l:r]);X[l:r]=x;Z[l:r]=z;magnitude[l:r]=n;fallback[l:r]=zero;phase[l:r]=phase_hash(x)
        # Rare attacks first for disjoint Normal allocation. T1 already fixed.
        order=sorted(range(1,10),key=lambda i:len(train_candidates[i]))
        for i in order:
            selected[i]=take_train(train_candidates[i],normal_cells[0],bins,raw,phase,used,a.cap,rng);used[selected[i]]=True
        selections={(i,0):selected[i] for i in range(10)}
        audit=[];forbidden=np.unique(phase[np.concatenate(list(selected.values()))])
        for s in (1,2):
            for i in sorted(range(10),key=lambda i:len(attacks[i])):
                attack=attacks[i][part[attacks[i]]==s]
                ix,rejected,capped,missing=eval_match(attack,normal_cells[s],bins,phase,forbidden,used,a.eval_normal_ratio,rng,a.eval_attack_cap)
                selections[i,s]=ix;used[ix]=True
                audit.append(dict(task=i+1,split=SPLITS[s],attack_candidates=len(attack),excluded_phase_priority=rejected,excluded_eval_cap=capped,excluded_no_matched_normal=missing,retained_attack=int((cls[ix]!=0).sum())))
            forbidden=np.unique(np.r_[forbidden,phase[np.concatenate([selections[i,s] for i in range(10)])]])
        pd.DataFrame(audit).to_csv(out/'evaluation_filter_audit.csv',index=False)
        all_ix=np.concatenate(list(selections.values()));assert len(np.unique(ids[all_ix]))==len(all_ix)
        # Verify global disjointness of both raw and phase groups; hash collisions only make this stricter.
        overlap=[]
        for kind,h in [('raw',raw),('phase',phase)]:
            groups=[np.unique(h[np.concatenate([selections[i,s] for i in range(10)])]) for s in range(3)]
            for l,r in ((0,1),(0,2),(1,2)):
                n=len(np.intersect1d(groups[l],groups[r],assume_unique=True));overlap.append(dict(kind=kind,left=SPLITS[l],right=SPLITS[r],shared_groups=n))
                if n: raise RuntimeError('Cross-partition overlap')
        pd.DataFrame(overlap).to_csv(out/'fingerprint_phase_overlap.csv',index=False)
        arrays=[];combined={};counts=[];time_rows=[];clip_rows=[];concentration=[];fidelity=[];manifests=[];manifest_rows=[];group_conflicts=[];baseline=[];shift=[]
        for i,c in enumerate(TASK_ATTACKS):
            name=f'Task{i+1:02d}_'+('Recurrence_' if i==9 else '')+f'Normal_vs_{c}'
            prefix=f'task_{i+1}_{name.lower()}';d={'task_name':np.asarray(name),'n_qubits':np.asarray(a.qubits),'feature_names':np.asarray(features),'label_0_name':np.asarray('Normal'),'label_1_name':np.asarray('Attack'),'subtype_names':np.asarray(ALL_EXPECTED_CLASSES)}
            for s,split in enumerate(SPLITS):
                ix=selections[i,s];y=(cls[ix]!=0).astype(np.uint8);x=np.asarray(X[ix]);z=np.asarray(Z[ix]);rh=raw[ix];ph=phase[ix];rw=weights(rh);pw=weights(ph)
                if not np.allclose(np.linalg.norm(x.astype('f8'),axis=1),1,atol=1e-6,rtol=0):raise RuntimeError('Bad amplitude norms')
                if s==0 and (len(np.unique(rh))!=len(ix) or len(np.unique(ph))!=len(ix) or not np.array_equal(np.bincount(y),[a.cap,a.cap])):raise RuntimeError('Training diversity/budget failure')
                rm,rc=conflicts(rh,y);pm,pc=conflicts(ph,y)
                group_conflicts.append(dict(task=i+1,split=split,raw_conflicting_groups=rc,raw_affected_rows=int(rm.sum()),phase_conflicting_groups=pc,phase_affected_rows=int(pm.sum())))
                short='val' if s==1 else split
                fields=dict(X=x,Z=z,y=y,flow_id=ids[ix],stime=t[ix],subtype=cls[ix],time_cell=bins[ix],raw_group=rh,phase_group=ph,raw_group_weight=rw,phase_group_weight=pw,raw_ambiguous=rm,phase_ambiguous=pm,magnitude=magnitude[ix])
                for k,v in fields.items():d[f'{k}_{short}']=v;combined[f'{prefix}_{k}_{split}']=v
                manifests.append(pd.DataFrame(dict(task=i+1,split=split,array_row=np.arange(len(ix)),flow_id=ids[ix],stime=t[ix],label=y,subtype=cls[ix],raw_group=rh,phase_group=ph,time_cell=bins[ix])))
                for label in (0,1):
                    mask=y==label; nr=len(np.unique(rh[mask]));np_=len(np.unique(ph[mask]))
                    if s and min(nr,np_)<a.min_eval_groups:raise ValueError(f'{name}/{split}/label {label}: only {nr} raw and {np_} phase groups; min={a.min_eval_groups}. Do not conceal rare-class shortage.')
                    counts.append(dict(task=i+1,task_name=name,split=split,label=label,rows=int(mask.sum()),unique_raw_groups=nr,unique_phase_groups=np_,min_stime=int(t[ix][mask].min()),max_stime=int(t[ix][mask].max())))
                    for b,cell in make_cells(ix[mask],bins).items():time_rows.append(dict(task=i+1,split=split,label=label,time_cell=b,rows=len(cell)))
                    dom=np.max(x[mask]**2,axis=1);concentration.append(dict(task=i+1,split=split,label=label,rows=len(dom),mean_max_probability=float(dom.mean()),p95_max_probability=float(np.quantile(dom,.95)),fraction_gt_0_9=float((dom>.9).mean()),fallback_rows=int(fallback[ix][mask].sum())))
                v=np.sign(raw_data[ix])*np.log1p(np.abs(raw_data[ix]));v=np.where(np.isnan(v),model.med,v)
                for j,f in enumerate(features):clip_rows.append(dict(task=i+1,split=split,feature=f,rows=len(ix),clipped=int(((v[:,j]<model.lo[j])|(v[:,j]>model.hi[j])).sum()),outside_T1_fit_range=int(((v[:,j]<model.fit_min[j])|(v[:,j]>model.fit_max[j])).sum())))
                if s:
                    tr=selected[i];ty=(cls[tr]!=0).astype(np.uint8)
                    for label in (0,1):
                        q=x[y==label];ref=np.asarray(X[tr[ty!=label]]).astype(np.float64);maxf=[]
                        for l in range(0,len(q),4096):maxf.append(np.max((q[l:l+4096].astype(np.float64)@ref.T)**2,axis=1))
                        mx=np.clip(np.concatenate(maxf),0,1);fidelity.append(dict(task=i+1,split=split,label=label,rows=len(mx),opposite_fidelity_ge_0999=int((mx>=.999).sum()),mean_max_opposite_fidelity=float(mx.mean())))
                    # Task-aware time-only diagnostic using minute bins from selected train (unseen bins default Normal).
                    minute=t[tr]//60;tab=pd.crosstab(minute,ty).reindex(columns=[0,1],fill_value=0);mapping=(tab[1]>tab[0]).astype(int).to_dict()
                    pred=np.array([mapping.get(k,0) for k in t[ix]//60]);sec_tab=pd.crosstab(t[tr],ty).reindex(columns=[0,1],fill_value=0);sec_mapping=(sec_tab[1]>sec_tab[0]).astype(int).to_dict();sec_pred=np.array([sec_mapping.get(k,0) for k in t[ix]]);baseline.append(dict(task=i+1,split=split,always_normal_accuracy=float((y==0).mean()),always_normal_balanced_accuracy=.5,minute_only_accuracy=float((pred==y).mean()),minute_only_balanced_accuracy=float(balanced_accuracy_score(y,pred)),minute_only_raw_group_balanced_accuracy=float(balanced_accuracy_score(y,pred,sample_weight=rw)),second_only_balanced_accuracy=float(balanced_accuracy_score(y,sec_pred)),second_only_raw_group_balanced_accuracy=float(balanced_accuracy_score(y,sec_pred,sample_weight=rw))))
            file=out/f'{name}.npz';np.savez_compressed(file,**d)
            with np.load(file,allow_pickle=False) as check:
                for k,v in d.items():
                    if not np.array_equal(v,check[k]):raise RuntimeError(f'Archive round trip failed: {name}/{k}')
            manifest_rows.append(dict(task=i+1,task_index=i,task_name=name,archive=file.name,attack_family=c,sha256=digest(file)))
            arrays.append(d);print(f'[TASK {i+1:02d}] '+', '.join(f'{s}: {len(selections[i,j]):,}' for j,s in enumerate(SPLITS)),flush=True)
        counts=pd.DataFrame(counts);counts.to_csv(out/'task_counts.csv',index=False)
        timing=pd.DataFrame(time_rows);timing.to_csv(out/'time_cell_class_counts.csv',index=False)
        table=timing.pivot(index=['task','split','time_cell'],columns='label',values='rows').fillna(0)
        ratio=np.where(table.index.get_level_values('split')=='train',1,a.eval_normal_ratio)
        if not np.array_equal(table[0].to_numpy(),table[1].to_numpy()*ratio):raise RuntimeError('Time matching invariant failed')
        for name,rows in [('clipping_audit',clip_rows),('amplitude_concentration',concentration),('label_fidelity_audit',fidelity),('local_label_conflicts',group_conflicts),('time_only_baseline',baseline),('task_manifest',manifest_rows)]:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        for label in (0,1):
            ix1=selected[0];ix10=selected[9];z1=np.asarray(Z[ix1[(cls[ix1]!=0)==label]]);z10=np.asarray(Z[ix10[(cls[ix10]!=0)==label]])
            for j,f in enumerate(features):shift.append(dict(label=label,feature=f,wasserstein_standardized_train=float(wasserstein_distance(z1[:,j],z10[:,j]))))
        pd.DataFrame(shift).to_csv(out/'recurrence_feature_shift_train.csv',index=False)
        pd.concat(manifests,ignore_index=True).to_csv(out/'split_manifest.csv',index=False)
        global_diversity=[]
        for s,split in enumerate(SPLITS):
            ix=np.concatenate([selections[i,s] for i in range(10)]);y=(cls[ix]!=0).astype(np.uint8);_,rc=conflicts(raw[ix],y);_,pc=conflicts(phase[ix],y)
            global_diversity.append(dict(split=split,rows=len(ix),unique_raw_groups=len(np.unique(raw[ix])),unique_phase_groups=len(np.unique(phase[ix])),raw_conflicting_groups=rc,phase_conflicting_groups=pc))
            print(f'[GLOBAL {split}] {len(ix):,} rows, {len(np.unique(phase[ix])):,} phase groups, {pc} opposite-label phase groups',flush=True)
        pd.DataFrame(global_diversity).to_csv(out/'encoded_diversity.csv',index=False)
        combined.update(n_qubits=np.asarray(a.qubits),feature_names=np.asarray(features),task_names=np.asarray([r['task_name'] for r in manifest_rows]))
        combined_path=out/'unsw_qhat_tasks.npz';np.savez_compressed(combined_path,**combined)
        with np.load(combined_path,allow_pickle=False) as check:
            if set(check.files)!=set(combined):raise RuntimeError('Combined archive missing keys')
            for k,v in combined.items():
                if not np.array_equal(v,check[k]):raise RuntimeError(f'Combined archive round trip failed: {k}')
        dump(out/'task_schedules.json',dict(canonical=list(range(1,11)),offline_recurrence_preserving=[[1,2,3,4,5,6,7,8,9,10],[1,5,3,7,2,8,4,9,6,10],[1,9,8,7,6,5,4,3,2,10],[1,3,6,9,2,5,8,4,7,10],[1,7,4,9,5,2,6,3,8,10]]))
        dump(out/'preprocessing_metadata.json',dict(dataset='Original UNSW-NB15 four raw CSVs',version='2.0',source_url='https://research.unsw.edu.au/projects/unsw-nb15-dataset',source_rows=len(t),source_files=source,script_sha256=digest(Path(__file__)),combined_archive_sha256=digest(combined_path),python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,seed=a.seed,cap_per_class=a.cap,qubits=a.qubits,amplitude_dimension=width,features=features,feature_set=a.feature_set,training_fit='selected T1 only; train-only retry if exact phase duplicates; signed log then median impute, optional quantile clipping and frozen scale floor',clip=a.clip,scale_floor=a.scale_floor,split='offline deterministic global raw hash groups approximate 70/15/15, followed by time matching and phase priority filtering',phase_rule='exact float32 amplitude bytes modulo global sign; conservative 64-bit hashes (collisions merge groups)',time_bin_minutes=a.bin_minutes,recurrence_cut_unix=cut,recurrence_early_attack_rows=len(attacks[0]),recurrence_late_attack_rows=len(attacks[9]),eval_normal_ratio=a.eval_normal_ratio,eval_attack_cap=a.eval_attack_cap,min_eval_groups=a.min_eval_groups,task_identity='available; align model conditioning or distinguish task-aware vs task-agnostic',label_semantics='Normal 0, any attack 1',prevalence='designed matched case-control; not natural prevalence',limitations=['offline access to all tasks for partition and matching','no global chronological training stream; time bins can share sessions or hosts','time-bin matching does not remove within-bin or synthetic-generator confounding','group weights control exact duplicates, not independent samples','not official UNSW train/test split','recurrence is not proof of concept drift','context features may encode generator shortcuts or noncausal counts','Worms uncertainty remains high'],selected_rows=int(len(all_ix)),source_unused_rows=int(len(t)-len(all_ix)),combined_archive=combined_path.name))
        if not a.no_figures:make_figures(out,features,cls,attacks,t,cut,counts,arrays)
        if any(digest(a.input/r['file'])!=r['sha256'] for r in source):raise RuntimeError('Source file changed')
        if a.output.exists():raise FileExistsError(a.output)
        os.rename(out,a.output)
    print(f'[PASS] Verified dataset published: {a.output}',flush=True)

if __name__=='__main__':main()
