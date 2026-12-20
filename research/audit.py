"""Recompute review evidence and a diagnostic refit of the legacy Cox model."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from src.features_kr import FeaturizerKR
from research.competing import observed, aalen_johansen

def main():
    out=Path('results/benchmark_v2');out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv('data/episodes_kr.csv.gz',parse_dates=['intake_time','end_time'])
    counts=d.outcome_type.value_counts()
    evidence=dict(n=len(d),outcomes={k:dict(n=int(v),percent=100*v/len(d)) for k,v in counts.items()},
        duplicate_ids=int(d.animal_id.duplicated().sum()),negative_raw_intervals=int((d.end_time<d.intake_time).sum()),
        shelters=int(d.care_name.nunique()),windows={})
    for days in [90,365]:
        train=d[(d.intake_time<'2025-01-01')&(d.intake_time>=pd.Timestamp('2025-01-01')-pd.Timedelta(days=days))]
        hidden=(train.end_time>pd.Timestamp('2025-01-01'))
        evidence['windows'][str(days)]={'n':len(train),'future_end_hidden':int(hidden.sum()),'fraction':float(hidden.mean())}
    test=d[(d.intake_time>='2025-01-01')&(d.intake_time<'2025-07-01')]
    z=np.load('results/kr/cox_model.npz'); fz=FeaturizerKR.from_state(json.loads(str(z['meta'])))
    risk=fz.transform(test)@z['w'];groups=np.digitize(risk,np.quantile(risk,[1/3,2/3]))
    t,e=observed(test,'2026-12-18');evidence['legacy_groups']=[]
    for g in range(3):
        sel=groups==g;aj=aalen_johansen(t[sel],e[sel],[90])[0]
        evidence['legacy_groups'].append(dict(group=g,n=int(sel.sum()),final_adopted=float(np.mean(e[sel]==1)),
            aj_adopted90=float(aj[1]),aj_still_in_care90=float(aj[0])))
    (out/'audit.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2))
    # Diagnostic refit, not a claim that this is the exact deployed penalized model.
    from lifelines import CoxPHFitter
    from lifelines.statistics import proportional_hazard_test
    train=d[(d.intake_time>='2024-01-01')&(d.intake_time<'2025-01-01')].sample(8000,random_state=42)
    t,e=observed(train,'2025-01-01'); fz=FeaturizerKR().fit(train);X=fz.transform(train)
    keep=X.std(0)>.025; names=np.array(fz.names_for())[keep]
    frame=pd.DataFrame(X[:,keep],columns=names);frame['duration']=t;frame['event']=(e==1).astype(int)
    fit=CoxPHFitter(penalizer=.01).fit(frame,'duration','event')
    result=proportional_hazard_test(fit,frame,time_transform='rank').summary.sort_values('p')
    n=len(result); result['q_BH']=np.minimum.accumulate((result.p.to_numpy()*n/np.arange(1,n+1))[::-1])[::-1].clip(0,1)
    result.to_csv(out/'ph_diagnostic.csv')
    meta=dict(n=len(frame),events=int(frame.event.sum()),seed=42,penalizer=.01,features=n,
        rejected_BH_05=int((result.q_BH<.05).sum()),implementation='lifelines rank-time scaled Schoenfeld test',
        scope='Diagnostic penalized refit, not a formal certificate for deployed model. Multiple testing BH; no cluster adjustment. Exploratory.',
        implication='Non-crossing aggregate curves do not establish proportional hazards.')
    (out/'ph_diagnostic.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(evidence,ensure_ascii=False,indent=2));print(meta);print(result.head(8))

if __name__=='__main__':
    with threadpool_limits(limits=2): main()
