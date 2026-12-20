"""Render executed results and a fixed-prediction timestamp stress test."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from research.competing import observed,CensoringKM,horizon_target
from research.benchmark import scores

OUT=Path('results/benchmark_v2')
LABEL={'AJ':'Aalen-Johansen','logistic':'Logistic','hist_boost':'Boosting',
       'cause_specific_cox':'Competing Cox','legacy_net_cox':'Single-cause net Cox'}

def main():
    frames=[]
    for folder,scenario in [('benchmark_v2','Temporal'),('benchmark_v2_late','Later period'),('benchmark_v2_unseen','Unseen shelters')]:
        p=Path('results')/folder
        if (p/'metrics.csv').exists():
            frame=pd.read_csv(p/'metrics.csv');frame=frame[(frame.seed==0)&(frame.horizon==90)].copy();frame['scenario']=scenario
            frames.append(frame)
    all_scores=pd.concat(frames,ignore_index=True);all_scores.to_csv(OUT/'scenario_summary.csv',index=False)
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),layout='constrained')
    cal=pd.read_csv(OUT/'calibration.csv')
    for name in LABEL:
        sub=cal[(cal.model==name)&(cal.horizon==90)&(cal.n>=50)]
        axes[0].plot(sub.predicted,sub.observed,'o-',label=LABEL[name],markersize=4)
    axes[0].plot([0,1],[0,1],':',color='gray');axes[0].set(xlabel='Mean predicted 90-day adoption',ylabel='Observed fraction (update-time proxy)',title='Calibration on 2025 H1',xlim=(0,1),ylim=(0,1));axes[0].legend(fontsize=8)
    pivot=all_scores.pivot(index='model',columns='scenario',values='brier').rename(index=LABEL)
    pivot.plot.barh(ax=axes[1],color=['#597F68','#AB7952','#779CAF']);axes[1].set(xlabel='90-day Brier score (lower is better)',ylabel='',title='Generalization checks');axes[1].legend(fontsize=8)
    fig.savefig(OUT/'benchmark_summary.png',dpi=200);plt.close(fig)
    d=pd.read_csv('data/episodes_kr.csv.gz',parse_dates=['intake_time','end_time'])
    test=d[(d.intake_time>='2025-01-01')&(d.intake_time<'2025-07-01')]
    t,e=observed(test,'2026-12-18');pred=np.load(OUT/'predictions.npz');rows=[]
    for shift in [-30,-7,0,7,30]:
        perturbed=np.where(e>0,np.maximum(.5,t+shift),t);g=CensoringKM().fit(perturbed,e)
        y,w=horizon_target(perturbed,e,90,g)
        for name in LABEL:
            rows.append(dict(shift_days=shift,model=name,**scores(y,pred[f'{name}__0__90'],w)))
    pd.DataFrame(rows).to_csv(OUT/'timestamp_sensitivity.csv',index=False)
    print(all_scores[['scenario','model','brier','auc','observed','predicted']].to_string(index=False))

if __name__=='__main__':main()
