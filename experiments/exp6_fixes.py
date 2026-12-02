"""Fixes requested in review:
(1) nested threshold selection -- t* chosen on inner OOF of the outer training fold only
(2) Friedman across datasets (Demsar's framework proper), reported alongside the fold-level analysis
"""
import json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.stats import friedmanchisquare, rankdata, studentized_range
import cr_common as C
RS=42; CB, CG = 5.0, 1.0
ths=np.linspace(0.02,0.98,97)
def cost(p,y,t):
    acc=p>=t
    return ((y==0)&acc).sum()*CB + ((y==1)&~acc).sum()*CG
def model(): return CalibratedClassifierCV(HistGradientBoostingClassifier(random_state=RS),method='sigmoid',cv=3)

X,y=C.load_gc(); Xv=X.values
outer=RepeatedStratifiedKFold(n_splits=5,n_repeats=3,random_state=RS)
rec=[]
for k,(tr,te) in enumerate(outer.split(Xv,y)):
    # inner OOF on the outer-training part only
    oof=np.zeros(len(tr))
    for itr,ite in StratifiedKFold(5,shuffle=True,random_state=RS+k).split(Xv[tr],y[tr]):
        m=model().fit(Xv[tr][itr],y[tr][itr]); oof[ite]=m.predict_proba(Xv[tr][ite])[:,1]
    tstar=ths[int(np.argmin([cost(oof,y[tr],t) for t in ths]))]
    m=model().fit(Xv[tr],y[tr]); p=m.predict_proba(Xv[te])[:,1]
    rec.append(dict(fold=k,t_star=float(tstar),cost_05=float(cost(p,y[te],0.5)),
                    cost_star=float(cost(p,y[te],tstar)),n=len(te)))
d=pd.DataFrame(rec)
d['red']=100*(d.cost_05-d.cost_star)/d.cost_05
rng=np.random.RandomState(RS)
bs=[d.red.values[rng.randint(0,len(d),len(d))].mean() for _ in range(10000)]
nested=dict(folds=len(d),
    t_star_mean=float(d.t_star.mean()),t_star_min=float(d.t_star.min()),t_star_max=float(d.t_star.max()),
    cost05_per_app=float(d.cost_05.sum()/d.n.sum()),coststar_per_app=float(d.cost_star.sum()/d.n.sum()),
    reduction_pooled=float(100*(d.cost_05.sum()-d.cost_star.sum())/d.cost_05.sum()),
    reduction_mean=float(d.red.mean()),ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))],
    folds_improved=int((d.cost_star<d.cost_05).sum()))

# Friedman across datasets (N=3), Demsar proper
P=pd.read_csv('res_panel.csv')
M=P.groupby(['dataset','model']).roc_auc.mean().unstack()   # rows=datasets
chi2,p=friedmanchisquare(*[M[c].values for c in M.columns])
k,N=M.shape[1],M.shape[0]
q=studentized_range.ppf(0.95,k,np.inf)/np.sqrt(2); cd=q*np.sqrt(k*(k+1)/(6*N))
ranks=np.apply_along_axis(lambda r: rankdata(-r),1,M.values).mean(0)
across=dict(k=int(k),N=int(N),chi2=float(chi2),df=int(k-1),p=float(p),cd=float(cd),
    mean_ranks={c:float(r) for c,r in zip(M.columns,ranks)},
    max_rank_gap=float(ranks.max()-ranks.min()))
json.dump(dict(nested_threshold=nested,friedman_across=across),open('res_fixes.json','w'),indent=1)
print(json.dumps(nested,indent=1)); print('ACROSS datasets:',{k:v for k,v in across.items() if k!='mean_ranks'})
