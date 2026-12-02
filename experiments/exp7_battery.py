"""E7: kappa forensic analysis of the published tables of the audited study,
plus the full seven-check battery reported in the manuscript."""
import json, credaudit as CA, cr_common as C, cr_models as M
T = {'SMOTE (Table II)':[('Naive Bayes',.75,.50),('Decision Tree',.76,.52),('RF',.84,.69),('KNN',.62,.23),('LR',.74,.48),('SVM',.50,.38),('AdaBoost',.80,.60),('Gradient Boosting',.83,.66),('XGBoost',.84,.69),('Voting',.82,.65),('Stacking',.82,.65)],
 'NearMiss (Table III)':[('Naive Bayes',.79,.59),('Decision Tree',.71,.42),('RF',.79,.59),('KNN',.62,.26),('LR',.75,.51),('SVM',.58,.18),('AdaBoost',.79,.59),('Gradient Boosting',.75,.51),('XGBoost',.76,.53),('Voting',.78,.56),('Stacking',.75,.51)],
 'SMOTETomek (Table IV)':[('Naive Bayes',.75,.48),('Decision Tree',.83,.66),('RF',.86,.72),('KNN',.62,.24),('LR',.77,.53),('SVM',.48,-.03),('AdaBoost',.84,.68),('Gradient Boosting',.86,.72),('XGBoost',.82,.65),('Voting',.87,.74),('Stacking',.87,.74)],
 'RandomOver (Table V)':[('Naive Bayes',.69,.34),('Decision Tree',.84,.67),('RF',.90,.77),('KNN',.59,.34),('LR',.68,.38),('SVM',.55,.38),('AdaBoost',.73,.46),('Gradient Boosting',.77,.53),('XGBoost',.88,.71),('Voting',.90,.78),('Stacking',.93,.78)]}
TOL=0.025; kf={'tol':TOL,'tables':[],'rows':[]}
for t,rows in T.items():
    fit=sum(1 for _,a,k in rows if abs((2*a-1)-k)<=TOL)
    kf['tables'].append({'table':t,'fit':fit,'n':len(rows),'maxdev':round(max(abs((2*a-1)-k) for _,a,k in rows),3)})
    for m,a,k in rows:
        d=abs((2*a-1)-k)
        if d>TOL: kf['rows'].append({'table':t,'model':m,'acc':a,'kappa_printed':k,'kappa_implied':round(2*a-1,2),'dev':round(d,2),'acc_implied':round((k+1)/2,3)})
kf['fit_234']=sum(x['fit'] for x in kf['tables'][:3]); kf['n_234']=33
kf['fit_5']=kf['tables'][3]['fit']; kf['n_5']=11
json.dump(kf,open('kappa_forensic.json','w'),indent=1)
r=[CA.pipeline_order(m) for m in M.build_models().values()]
bt={'d3':dict(n=len(r),severities=sorted(set(f.severity for f in r)),summary=r[0].summary),
    'd4':{k:CA.trivial_baselines(*l()).detail for k,(_,l) in C.DATASETS.items()},
    'd5':{t:dict(sev=CA.kappa_consistency(rows).severity,fit=CA.kappa_consistency(rows).detail['fit'],n=CA.kappa_consistency(rows).detail['n']) for t,rows in T.items()}}
json.dump(bt,open('res_battery.json','w'),indent=1)
print('kappa: T2-4',kf['fit_234'],'/33;  T5',kf['fit_5'],'/11;  D3',bt['d3']['severities'])
