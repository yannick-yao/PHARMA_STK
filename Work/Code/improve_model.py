import pandas as pd, numpy as np
from scipy.optimize import minimize
W='D:/Workspace/PROJET DATAPROJECTLAB/Work/'
tr=pd.read_csv(W+'Data/pharmastock_train.csv'); te=pd.read_csv(W+'Data/pharmastock_test.csv')
def prep(d,start):
    d=d[d.id.str.startswith('CONSO')].copy(); n=d.id.str[5:].astype(int)-1
    d['date']=pd.Timestamp(start)+pd.to_timedelta(n//59,unit='D'); d['pos']=n%59
    for c in ['id_medicament','id_service']: d[c]=d[c].str.strip().str.upper().str.replace('-','')
    d['pair']=d.id_medicament+d.id_service; return d
tr=prep(tr,'2022-01-01'); te=prep(te,'2022-01-01')
te=te.set_index('id').loc[pd.read_csv(W+'Data/sample_submission.csv').id].reset_index()
pm=tr.groupby('pos').pair.agg(lambda x:x.mode()[0]); te['pair']=te.pos.map(pm)
print(te.date.min(),te.date.max(),te.pair.nunique(),tr.date.max())
tr['y']=tr.target.where(tr.target>=0); tr=tr.dropna(subset=['y']); tr=tr[tr.y<=40]
tr=tr[['pair','date','y']]
def mult_old(d):
    m=d.date.dt.month
    s=np.where(m.isin([11,12,1,2]),1.25,np.where(m.isin([6,7,8]),.85,1.))
    w=np.where(d.date.dt.day_of_week>=5,.75,1.)
    t=(d.date-pd.Timestamp('2022-01-01')).dt.days
    return s*w*(1+.11*t/365)
def old(h,t):
    h=h.copy();h['m']=mult_old(h);B=h.groupby('pair').apply(lambda d:(d.y+.5).sum()/d.m.sum()).round(0)
    return t.pair.map(B).values*mult_old(t)-.5
def feats(d):
    X=pd.DataFrame(index=d.index)
    for m in range(1,13): X[f'm{m}']=(d.date.dt.month==m).astype(float)
    X['we']=(d.date.dt.day_of_week>=5).astype(float)
    X['t']=(d.date-pd.Timestamp('2022-01-01')).dt.days/365
    return X
def glm(h,t,round_B=False):
    # multiplicative model on y+0.5: mu=B_pair*exp(month_eff + we*a)*(1+b t); fit by nonlinear LS on pooled data
    pairs=sorted(h.pair.unique()); pi={p:i for i,p in enumerate(pairs)}
    ip=h.pair.map(pi).values; mon=h.date.dt.month.values-1; we=(h.date.dt.day_of_week>=5).values.astype(float)
    tt=((h.date-pd.Timestamp('2022-01-01')).dt.days/365).values; z=(h.y+.5).values
    def unpack(p): return np.exp(p[:len(pairs)]),np.concatenate([[0],p[len(pairs):len(pairs)+11]]),p[-2],p[-1]
    def f(p):
        B,me,a,b=unpack(p); mu=B[ip]*np.exp(me[mon]+a*we)*(1+b*tt); return mu
    def loss(p): r=z-f(p); return np.mean(r**2)
    p0=np.concatenate([np.log(np.full(len(pairs),7.)),np.zeros(11),[np.log(.75),.1]])
    res=minimize(loss,p0,method='L-BFGS-B'); B,me,a,b=unpack(res.x)
    if round_B: B=np.round(B/ np.exp(me[0]) )*np.exp(me[0])
    ipt=t.pair.map(pi).values; mont=(t.date.dt.month.values-1).astype(int); wet=(t.date.dt.day_of_week>=5).values.astype(float)
    ttt=((t.date-pd.Timestamp('2022-01-01')).dt.days/365).values
    return B[ipt]*np.exp(me[mont]+a*wet)*(1+b*ttt)-.5, (me,a,b)
rm=lambda y,p:np.sqrt(np.mean((y-p)**2))
folds=['2023-05-31','2024-02-29','2024-03-31','2024-04-30']
R={k:[] for k in ['old','glm','glm_rB']}
for c in folds:
    c=pd.Timestamp(c);h=tr[tr.date<=c];t=tr[(tr.date>c)&(tr.date<=c+pd.Timedelta(days=30))]
    R['old'].append(rm(t.y,old(h,t)));R['glm'].append(rm(t.y,glm(h,t)[0]));R['glm_rB'].append(rm(t.y,glm(h,t,True)[0]))
for k,v in R.items(): print(k,np.round(v,4),round(np.mean(v),4))
p,(me,a,b)=glm(tr,te); print('month eff',np.round(np.exp(me),3),'we',np.exp(a),'trend',b)

# --- variantes autour du modèle structurel (tout est estimé sur l'historique seul) ---
def old2(h,t,c=.5,rnd=True,tr_b=.11):
    def mm(d):
        m=d.date.dt.month
        s=np.where(m.isin([11,12,1,2]),1.25,np.where(m.isin([6,7,8]),.85,1.))
        w=np.where(d.date.dt.day_of_week>=5,.75,1.)
        return s*w*(1+tr_b*(d.date-pd.Timestamp('2022-01-01')).dt.days/365)
    h=h.copy();h['m']=mm(h);B=h.groupby('pair').apply(lambda d:(d.y+c).sum()/d.m.sum())
    if rnd: B=B.round(0)
    return t.pair.map(B).values*mm(t)-c
folds=['2023-05-31','2023-08-31','2024-02-29','2024-03-31','2024-04-30']
V={'base':dict(),'noround':dict(rnd=False),'c=.4':dict(c=.4),'c=.6':dict(c=.6),'tr.10':dict(tr_b=.10),'tr.12':dict(tr_b=.12)}
for k,kw in V.items():
    r=[]
    for c in folds:
        c=pd.Timestamp(c);h=tr[tr.date<=c];t=tr[(tr.date>c)&(tr.date<=c+pd.Timedelta(days=30))]
        r.append(rm(t.y,old2(h,t,**kw)))
    print(k,np.round(r,4),round(np.mean(r),4))
