"""Versioned temporal competing-outcome benchmark; run from repository root.

python -m research.benchmark --out results/benchmark_v2
Tuning uses 2024H1 validation only; final test is 2025H1. This retrospective
release cannot certify intake-time feature availability. See docs/DATASET_CARD.md.
"""
import argparse, hashlib, json, platform, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn import __version__ as sklearn_version
from threadpoolctl import threadpool_limits
from src.features_kr import FeaturizerKR
from src.models import CoxPH
from research.competing import observed, aalen_johansen, CensoringKM, horizon_target, cause_specific_cif

HORIZONS=[30,90,180]

def scores(y,p,w):
    p=np.clip(p,1e-8,1-1e-8); valid=w>0
    return dict(brier=float(np.mean(w*(y-p)**2)),
                log_loss=float(np.mean(-w*(y*np.log(p)+(1-y)*np.log1p(-p)))),
                auc=float(roc_auc_score(y[valid],p[valid],sample_weight=w[valid])),
                average_precision=float(average_precision_score(y[valid],p[valid],sample_weight=w[valid])),
                observed=float(np.sum(w*y)/w.sum()), predicted=float(np.average(p,weights=w)))

def main(args):
    start=time.time(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    path=Path('data/episodes_kr.csv.gz')
    df=pd.read_csv(path,parse_dates=['intake_time','end_time'],dtype={'animal_id':str}).fillna({'special_mark':''})
    if df.animal_id.duplicated().any(): raise ValueError('Duplicate episode identifiers')
    train=df[df.intake_time<'2024-01-01'].copy()
    val=df[(df.intake_time>='2024-01-01')&(df.intake_time<'2024-07-01')].copy()
    test=df[(df.intake_time>='2025-01-01')&(df.intake_time<'2025-07-01')].copy()
    if args.scenario=='late':
        test=df[(df.intake_time>='2025-07-01')&(df.intake_time<'2025-10-01')].copy()
    if args.scenario=='unseen_shelter':
        def held(d):
            keys=d.sido.fillna('')+'|'+d.care_name.fillna('')
            return keys.map(lambda k:int(hashlib.sha256(('gyeot-v2|'+k).encode()).hexdigest()[:8],16)%5==0)
        train=train[~held(train)].copy();val=val[~held(val)].copy();test=test[held(test)].copy()
        assert set(train.care_name).isdisjoint(set(test.care_name)) or set(train.sido+'|'+train.care_name).isdisjoint(set(test.sido+'|'+test.care_name))
    final=pd.concat([train,val],ignore_index=True)
    splits={'train':train,'validation':val,'test':test}
    manifest=pd.concat([d[['animal_id','care_name']].assign(split=k) for k,d in splits.items()])
    manifest.to_csv(out/'split_manifest.csv.gz',index=False)
    for a in splits:
        for b in splits:
            if a!=b: assert set(splits[a].animal_id).isdisjoint(splits[b].animal_id)
    tt,et=observed(train,'2024-01-01');tv,ev=observed(val,'2025-01-01')
    tf,ef=observed(final,'2025-01-01');te,ee=observed(test,'2026-12-18')
    fz=FeaturizerKR().fit(train);Xt=fz.transform(train);Xv=fz.transform(val)
    fzf=FeaturizerKR().fit(final);Xf=fzf.transform(final);Xe=fzf.transform(test)
    Gt=CensoringKM().fit(tt,et);Gv=CensoringKM().fit(tv,ev)
    Gf=CensoringKM().fit(tf,ef);Ge=CensoringKM().fit(te,ee)
    tuning=[]; predictions={}; selection={}
    for h in HORIZONS:
        yt,wt=horizon_target(tt,et,h,Gt);yv,wv=horizon_target(tv,ev,h,Gv)
        yf,wf=horizon_target(tf,ef,h,Gf)
        candidates=[]
        for C in [.1,1.]:
            m=LogisticRegression(C=C,max_iter=1000).fit(Xt,yt,sample_weight=wt)
            loss=scores(yv,m.predict_proba(Xv)[:,1],wv)['brier']
            candidates.append((loss,'logistic',C));tuning.append(dict(horizon=h,model='logistic',parameter=C,brier=loss))
        for leaves in [7,15]:
            m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=leaves,min_samples_leaf=50,
                learning_rate=.06,l2_regularization=1.,early_stopping=False,random_state=0).fit(Xt,yt,sample_weight=wt)
            loss=scores(yv,m.predict_proba(Xv)[:,1],wv)['brier']
            candidates.append((loss,'hist_boost',leaves));tuning.append(dict(horizon=h,model='hist_boost',parameter=leaves,brier=loss))
        for family in ['logistic','hist_boost']:
            best=min(x for x in candidates if x[1]==family);selection[f'{family}_{h}']=best[2]
            for seed in ([0] if family=='logistic' else [0,1,2]):
                if family=='logistic': m=LogisticRegression(C=best[2],max_iter=1000)
                else: m=HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=best[2],min_samples_leaf=50,
                    learning_rate=.06,l2_regularization=1.,early_stopping=False,random_state=seed)
                m.fit(Xf,yf,sample_weight=wf)
                predictions[(family,seed,h)]=m.predict_proba(Xe)[:,1]
        print('Finished horizon',h,flush=True)
    models=[]
    for cause in range(1,7):
        m=CoxPH(l2=.001).fit(Xf,tf,(ef==cause).astype(int))
        if not m.converged: raise RuntimeError(f'Cox did not converge: {cause}')
        models.append(m);print('Fitted cause',cause,flush=True)
    joint=cause_specific_cif(models,Xe,HORIZONS)
    assert np.allclose(joint.sum(2),1) and np.min(joint)>=0
    aj=aalen_johansen(tf,ef,HORIZONS)
    net=1-models[0].survival(Xe,np.array(HORIZONS))
    for j,h in enumerate(HORIZONS):
        predictions[('AJ',0,h)]=np.full(len(test),aj[j,1])
        predictions[('cause_specific_cox',0,h)]=joint[:,j,1]
        predictions[('legacy_net_cox',0,h)]=net[:,j]
    rows=[];cal=[];sub=[];target={}
    for h in HORIZONS:target[h]=horizon_target(te,ee,h,Ge)
    for (name,seed,h),p in predictions.items():
        y,w=target[h];rows.append(dict(model=name,seed=seed,horizon=h,**scores(y,p,w)))
        if seed!=0:continue
        # Equal-width bins retain absolute scale and include known negatives from competing exits.
        bins=np.minimum((p*10).astype(int),9)
        for b in range(10):
            ix=(bins==b)&(w>0)
            if ix.sum():cal.append(dict(model=name,horizon=h,bin=b,n=int(ix.sum()),
                predicted=float(np.average(p[ix],weights=w[ix])),observed=float(np.average(y[ix],weights=w[ix]))))
        if h==90:
            for col in ['animal_type','sido']:
                for value in sorted(test[col].unique()):
                    ix=(test[col]==value).to_numpy()
                    if ix.sum()<100 or len(np.unique(y[ix]))<2:continue
                    sub.append(dict(model=name,group=col,value=value,n=int(ix.sum()),**scores(y[ix],p[ix],w[ix])))
    # Paired cluster bootstrap of fixed-model differences; no training uncertainty claim.
    cluster=(test.sido.fillna('')+'|'+test.care_name.fillna('')).to_numpy()
    groups,inv=np.unique(cluster,return_inverse=True);rng=np.random.default_rng(42)
    boots=[]
    for h in HORIZONS:
        y,w=target[h];p0=predictions[('logistic',0,h)]
        for name in ['hist_boost','cause_specific_cox','legacy_net_cox']:
            delta=w*((y-predictions[(name,0,h)])**2-(y-p0)**2)
            sums=np.bincount(inv,weights=delta);counts=np.bincount(inv)
            vals=[]
            for _ in range(args.bootstrap):
                s=rng.integers(0,len(groups),len(groups));vals.append(sums[s].sum()/counts[s].sum())
            boots.append(dict(model=name,reference='logistic',horizon=h,delta=float(delta.mean()),
                lo=float(np.quantile(vals,.025)),hi=float(np.quantile(vals,.975)),replicates=args.bootstrap,clusters=len(groups)))
    pd.DataFrame(rows).to_csv(out/'metrics.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'validation.csv',index=False)
    pd.DataFrame(cal).to_csv(out/'calibration.csv',index=False)
    pd.DataFrame(sub).to_csv(out/'subgroups.csv',index=False)
    pd.DataFrame(boots).to_csv(out/'paired_cluster_bootstrap.csv',index=False)
    packed={f'{n}__{s}__{h}':p for (n,s,h),p in predictions.items()}
    np.savez_compressed(out/'predictions.npz',**packed)
    monotonic={n:float(np.mean(np.any(np.diff(np.column_stack([predictions[(n,0,h)] for h in HORIZONS]),axis=1)<0,axis=1))) for n in ['logistic','hist_boost']}
    meta=dict(version='2.0-proxy',scenario=args.scenario,data_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        counts={k:len(d) for k,d in splits.items()},final_train=len(final),features=len(fzf.names_for()),
        horizons=HORIZONS,selection=selection,python=platform.python_version(),numpy=np.__version__,
        pandas=pd.__version__,sklearn=sklearn_version,runtime_seconds=time.time()-start,
        horizon_curve_violations=monotonic,test_early_censored={str(h):int((target[h][1]==0).sum()) for h in HORIZONS},
        caveats=['Update-time proxy, not verified event date','Retrospective features may have been edited after intake',
                 'Marginal censoring weights assume independent censoring and positivity',
                 'Three boosting seeds are algorithm stability checks, not independent data replications',
                 'Bootstrap intervals conditional on fitted models; shelter names are imperfect cluster identifiers',
                 'Horizon classifiers are separate estimators, not a coherent full survival distribution'])
    (out/'run.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2))
    print(pd.DataFrame(rows).query('horizon==90').to_string(index=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='results/benchmark_v2');p.add_argument('--bootstrap',type=int,default=1000)
    p.add_argument('--scenario',choices=['temporal','late','unseen_shelter'],default='temporal')
    with threadpool_limits(limits=2):main(p.parse_args())
