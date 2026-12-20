"""Independent lifecycle-v1 90-day model experiment and public notebook export.

This is a separate experiment from the ongoing multimodal lifecycle run. It
uses the same frozen source and manifest, performs all selection on validation,
then reports fixed-model holdout metrics and grouped permutation importance.
"""
from __future__ import annotations
import argparse
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
import platform
import time
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from threadpoolctl import threadpool_limits

from research.competing import observed, CensoringKM, horizon_target, aalen_johansen
from research.cpu_survival import (TabularFeatures, PiecewiseRiskNet, predict_rates,
    rates_to_probabilities, train_net, EDGES, CAUSES)

ROOT = Path(__file__).resolve().parents[1]
TEST_SPLITS = ['test_seen', 'test_heldout']
MODEL_NAMES = ['AJ', 'logistic', 'hist_boost', 'nn_tabular_raw']
GROUPS = [
    ('age', '연령·60일 미만', ['age_years', 'under_60d'], ['age_years', 'under_60d']),
    ('weight', '체중', ['weight_kg'], ['log1p_weight_kg']),
    ('season', '접수 계절', ['intake_time'], ['month_sin', 'month_cos']),
    ('clinic', '동물병원 표시', ['care_name (병원 포함 여부만)'], ['care_is_clinic']),
    ('animal_type', '축종', ['animal_type'], []), ('breed', '품종', ['breed'], []),
    ('color', '털색', ['color'], []), ('sex', '성별', ['sex'], []),
    ('neuter', '중성화 기록', ['neuter'], []), ('sido', '지역', ['sido'], []),
]
LABELS = dict(AJ='집단 평균 AJ',logistic='로지스틱',hist_boost='히스토그램 부스팅',
              nn_tabular_raw='정형 신경망 앙상블')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''): digest.update(chunk)
    return digest.hexdigest()


def plain(value):
    if isinstance(value,dict): return {str(k):plain(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [plain(v) for v in value]
    if isinstance(value,np.ndarray): return plain(value.tolist())
    if isinstance(value,np.generic): return plain(value.item())
    if isinstance(value,float) and not np.isfinite(value): return None
    return value


def write_json(path,value):
    Path(path).write_text(json.dumps(plain(value),ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def feature_groups(names):
    """Partition each raw input's one-hot, missing-mask and derived columns."""
    result=[]; used=[]
    for key,label,source,bases in GROUPS:
        indices=[i for i,name in enumerate(names) if (name in bases or
            name in [b+'_missing' for b in bases] or (not bases and name.startswith(key+'=')))]
        if not indices: raise ValueError('Empty feature group: '+key)
        result.append(dict(feature=key,label=label,source_columns=source,
                           transformed_columns_count=len(indices),indices=indices)); used.extend(indices)
    if sorted(used)!=list(range(len(names))): raise ValueError('Groups must partition all input columns exactly once')
    return result


def permute_group(x,indices,permutation):
    """Change only an entire input block; target, weights and row order stay fixed."""
    permutation=np.asarray(permutation)
    if sorted(permutation.tolist())!=list(range(len(x))): raise ValueError('Expected a row permutation')
    result=np.array(x,copy=True); result[:,indices]=x[permutation][:,indices]
    return result


def scores(y,p,w):
    y,p,w=np.asarray(y),np.asarray(p),np.asarray(w)
    if y.shape!=p.shape or y.shape!=w.shape or not np.isfinite(p).all() or np.any(w<0) or w.sum()<=0:
        raise ValueError('Invalid predictions or weights')
    known=w>0; q=np.clip(p,1e-7,1-1e-7); two=len(np.unique(y[known]))>1
    return dict(n=len(y),known=int(known.sum()),effective_n=float(w.sum()**2/np.square(w).sum()),
        brier=float(np.mean(w*(y-p)**2)),logloss=float(np.mean(w*(-y*np.log(q)-(1-y)*np.log1p(-q)))),
        auc=float(roc_auc_score(y[known],p[known],sample_weight=w[known])) if two else None,
        average_precision=float(average_precision_score(y[known],p[known],sample_weight=w[known])) if two else None,
        predicted=float(np.average(p[known],weights=w[known])),observed=float(np.average(y[known],weights=w[known])))


def grouped_importance(x,y,w,predictor,groups,*,repeats=5,seed=20261220):
    """Positive delta means worse IPCW Brier after disrupting this input group.

    SD/min/max measure permutation randomness, not population confidence or
    fitting uncertainty. Whole transformed blocks preserve one-hot structure,
    missing masks and related derivations; the preprocessor remains fixed.
    """
    if repeats<2: raise ValueError('At least two repeats are needed')
    y,w=np.asarray(y),np.asarray(w); base=scores(y,predictor(x),w)
    permutations=[np.random.default_rng(seed+r).permutation(len(x)) for r in range(repeats)]
    rows=[]
    for group in groups:
        losses=[]; auc_drops=[]
        for perm in permutations:
            measured=scores(y,predictor(permute_group(x,group['indices'],perm)),w)
            losses.append(measured['brier'])
            auc_drops.append(base['auc']-measured['auc'] if base['auc'] is not None and measured['auc'] is not None else np.nan)
        delta=np.asarray(losses)-base['brier']
        rows.append(dict(feature=group['feature'],label=group['label'],n=len(x),repeats=repeats,
            baseline_brier=base['brier'],baseline_auc=base['auc'],permuted_brier_mean=float(np.mean(losses)),
            delta_mean=float(delta.mean()),delta_std=float(delta.std(ddof=1)),delta_min=float(delta.min()),delta_max=float(delta.max()),
            auc_drop_mean=float(np.mean(auc_drops)),auc_drop_std=float(np.std(auc_drops,ddof=1)),deltas=delta.tolist()))
    return rows


def load_parts(data_path,manifest_path,audit_path):
    """Validate frozen source/manifest and read only structured input fields."""
    audit=json.loads(Path(audit_path).read_text())
    data_hash=sha256(data_path); manifest_hash=sha256(manifest_path)
    if data_hash!=audit['files']['episodes.csv.gz']['sha256'] or manifest_hash!=audit['files']['split_manifest.csv.gz']['sha256']:
        raise ValueError('Frozen source or manifest hash mismatch')
    columns=['animal_id','care_id','primary_eligible','intake_time','end_time','outcome_type','duration_days',
        'animal_type','breed','color','sex','neuter','sido','age_years','weight_kg','under_60d','care_name']
    df=pd.read_csv(data_path,usecols=columns,dtype={'animal_id':'string','care_id':'string'},
                   parse_dates=['intake_time','end_time'],low_memory=False)
    manifest=pd.read_csv(manifest_path,dtype={'animal_id':'string','care_id':'string'})
    if df.animal_id.isna().any() or df.animal_id.duplicated().any() or manifest.animal_id.isna().any() or manifest.animal_id.duplicated().any():
        raise ValueError('Invalid episode IDs')
    if set(df.animal_id)!=set(manifest.animal_id) or len(df)!=audit['population']['master_rows']:
        raise ValueError('Manifest does not describe this population')
    aligned=manifest.set_index('animal_id').loc[df.animal_id]
    if not np.array_equal(aligned.care_id.to_numpy(),df.care_id.to_numpy()): raise ValueError('Shelter code mismatch')
    df['split']=aligned.split.to_numpy()
    names=['train','validation','calibration',*TEST_SPLITS]
    parts={name:df[df.split.eq(name)].reset_index(drop=True) for name in names}
    for name,part in parts.items():
        if len(part)!=audit['split']['counts'][name]: raise ValueError('Split row count mismatch')
        if not part.primary_eligible.astype(str).str.lower().eq('true').all(): raise ValueError('Ineligible model row')
    fitted=set(pd.concat([parts['train'],parts['validation']]).care_id)
    development=fitted|set(parts['calibration'].care_id)
    if not set(parts['test_seen'].care_id).issubset(fitted): raise ValueError('Seen agency not in final fitting')
    if set(parts['test_heldout'].care_id)&development: raise ValueError('Heldout agency leakage')
    return parts,audit,data_hash,manifest_hash


def bootstrap_delta(care_ids,delta,repeats=500,seed=20261220):
    """Paired agency-cluster bootstrap for a fixed prediction comparison."""
    names,inverse=np.unique(np.asarray(care_ids).astype(str),return_inverse=True)
    sums=np.bincount(inverse,weights=delta); counts=np.bincount(inverse)
    draw=np.random.default_rng(seed).integers(0,len(names),size=(repeats,len(names)))
    value=sums[draw].sum(1)/counts[draw].sum(1)
    return dict(delta=float(np.mean(delta)),lo=float(np.quantile(value,.025)),hi=float(np.quantile(value,.975)),clusters=len(names),repeats=repeats)


def run_experiment(args):
    start=time.monotonic(); started=datetime.now(ZoneInfo('Asia/Seoul')).isoformat()
    out=Path(args.results).resolve(); out.mkdir(parents=True,exist_ok=False); (out/'models').mkdir()
    torch.set_num_threads(args.threads)
    source_paths=['research/notebook_model_export.py','research/cpu_survival.py','research/competing.py']
    source_hashes={p:sha256(ROOT/p) for p in source_paths}
    for p in source_paths:
        dest=out/'source'/p; dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes((ROOT/p).read_bytes())
    parts,audit,data_hash,manifest_hash=load_parts(args.data,args.manifest,args.audit)
    final=pd.concat([parts['train'],parts['validation']],ignore_index=True)
    cutoffs=dict(train='2024-01-01',validation='2025-01-01',final_fit='2025-01-01',
                 calibration='2025-07-01',test_seen='2026-12-20',test_heldout='2026-12-20')
    labels={k:observed(v,cutoffs[k]) for k,v in parts.items()}
    tf,ef=observed(final,cutoffs['final_fit']); t,e=labels['train']; vt,ve=labels['validation']
    gt,gv,gf=CensoringKM().fit(t,e),CensoringKM().fit(vt,ve),CensoringKM().fit(tf,ef)
    yt,wt=horizon_target(t,e,90,gt); yv,wv=horizon_target(vt,ve,90,gv); yf,wf=horizon_target(tf,ef,90,gf)
    dev=TabularFeatures().fit(parts['train']); features=TabularFeatures().fit(final)
    xt,xv,xf=dev.transform(parts['train']),dev.transform(parts['validation']),features.transform(final)
    test_x={k:features.transform(parts[k]) for k in TEST_SPLITS}
    write_json(out/'features.json',features.state())
    print(dict(stage='data_ready',train=len(xt),validation=len(xv),final_train=len(xf),test={k:len(x) for k,x in test_x.items()},features=xf.shape[1]),flush=True)
    protocol=dict(experiment='notebook90-independent-v1',target='90-day adoption-record CIF using update-time proxies',
        separate_from='results/lifecycle_20261220/no_image (ongoing multimodal run)',horizon=90,
        neural_width_candidates=[64,128],max_epochs=args.epochs,seeds=[0,1,2],
        baseline_tuning='Validation IPCW Brier: logistic C=.1/1; boosting max_leaf_nodes=7/15 (150 iterations)',
        neural_selection='Early stop by validation NLL, choose width by validation 90-day IPCW Brier; final refit uses selected epoch count',
        preprocessing='Training-only medians, means/scales and categorical vocabulary; final preprocessing refit on train+validation',
        ensemble='Arithmetic mean of three seed-specific neural joint probabilities; not mean rates or mean metrics',
        calibration='No calibration fitted in this independent raw-model comparison; calibration cohort remains unused',
        test_use='Fixed-model evaluation and permutation diagnostics only, no test-based tuning or feature selection',
        threads=args.threads,device='cpu',feature_scope='Structured allowlist only; no narrative, images, identity, outcome or duration inputs')
    write_json(out/'protocol.json',protocol)
    selected={}; tuning=[]; fitted={}; history=[]
    for family,candidates in [('logistic',[.1,1.]),('hist_boost',[7,15])]:
        candidates_result=[]
        def factory(param):
            if family=='logistic': return LogisticRegression(C=param,max_iter=1000)
            return HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=param,min_samples_leaf=50,
                learning_rate=.06,l2_regularization=1.,early_stopping=False,random_state=0)
        for param in candidates:
            before=time.monotonic(); m=factory(param).fit(xt,yt,sample_weight=wt)
            score=scores(yv,m.predict_proba(xv)[:,1],wv)['brier']
            row=dict(model=family,horizon=90,parameter=param,validation_brier=score,elapsed_seconds=time.monotonic()-before)
            tuning.append(row); candidates_result.append(row)
            print(dict(stage='baseline_candidate',**row),flush=True)
        chosen=min(candidates_result,key=lambda row:row['validation_brier'])['parameter']
        selected[family]=dict(selected_parameter=chosen,candidates=candidates_result)
        fitted[family]=factory(chosen).fit(xf,yf,sample_weight=wf)
        for row in candidates_result: row['selected']=row['parameter']==chosen
        print(dict(stage='baseline_refit',model=family,chosen=chosen),flush=True)
    fitted['AJ']=float(aalen_johansen(tf,ef,[90])[0,1])
    joblib.dump(fitted,out/'models/baselines.joblib',compress=3)
    neural_choices=[]
    for width in [64,128]:
        m,hist,epoch=train_net(xt,t,e,width=width,epochs=args.epochs,validation=(xv,vt,ve),seed=0)
        history += [dict(phase='selection',mode='tabular',width=width,seed=0,**r) for r in hist]
        value=scores(yv,rates_to_probabilities(predict_rates(m,xv),[90])[:,0,1],wv)['brier']
        neural_choices.append(dict(width=width,epochs=epoch,validation_brier_90=value))
    chosen=min(neural_choices,key=lambda row:row['validation_brier_90'])
    selected['neural']=dict(chosen=chosen,candidates=neural_choices)
    neural=[]; seed_metrics=[]
    targets={k:horizon_target(*labels[k],90,CensoringKM().fit(*labels[k])) for k in TEST_SPLITS}
    for seed in range(3):
        m,hist,_=train_net(xf,tf,ef,width=chosen['width'],epochs=chosen['epochs'],seed=seed)
        history += [dict(phase='refit',mode='tabular',width=chosen['width'],seed=seed,**r) for r in hist]
        torch.save(dict(config=m.config,state_dict=m.state_dict(),edges=EDGES.tolist(),causes=CAUSES,seed=seed),out/f'models/tabular_seed{seed}.pt')
        neural.append(m)
        for k,x in test_x.items():
            y,w=targets[k]; p=rates_to_probabilities(predict_rates(m,x),[90])[:,0,1]
            seed_metrics.append(dict(split=k,model='nn_tabular_raw',horizon=90,seed=seed,**scores(y,p,w)))
        print(dict(stage='neural_refit',seed=seed,epochs=chosen['epochs']),flush=True)
    pd.DataFrame(history).to_csv(out/'training_history.csv',index=False)
    pd.DataFrame(tuning).to_csv(out/'selection_baselines.csv',index=False)
    pd.DataFrame(seed_metrics).to_csv(out/'seed_metrics.csv',index=False)
    write_json(out/'selection.json',selected)
    def predict_all(x,baselines,members):
        return dict(AJ=np.full(len(x),baselines['AJ']),logistic=baselines['logistic'].predict_proba(x)[:,1],
            hist_boost=baselines['hist_boost'].predict_proba(x)[:,1],
            nn_tabular_raw=np.mean([rates_to_probabilities(predict_rates(m,x),[90])[:,0,1] for m in members],axis=0))
    original={k:predict_all(x,fitted,neural) for k,x in test_x.items()}
    for k,pred in original.items(): np.savez_compressed(out/f'{k}_predictions.npz',**pred)
    restored_features=TabularFeatures.from_state(json.loads((out/'features.json').read_text()))
    restored=joblib.load(out/'models/baselines.joblib'); restored_neural=[]
    for seed in range(3):
        checkpoint=torch.load(out/f'models/tabular_seed{seed}.pt',map_location='cpu',weights_only=True)
        m=PiecewiseRiskNet(**checkpoint['config']); m.load_state_dict(checkpoint['state_dict']); m.eval(); restored_neural.append(m)
    predictors=dict(AJ=lambda x:np.full(len(x),restored['AJ']),
        logistic=lambda x:restored['logistic'].predict_proba(x)[:,1],
        hist_boost=lambda x:restored['hist_boost'].predict_proba(x)[:,1],
        nn_tabular_raw=lambda x:np.mean([rates_to_probabilities(predict_rates(m,x),[90])[:,0,1] for m in restored_neural],axis=0))
    groups=feature_groups(features.names); metrics=[]; importance=[]; verification=[]; calibration=[]; boots=[]
    for split,oldx in test_x.items():
        x=restored_features.transform(parts[split]); y,w=targets[split]
        if not np.array_equal(x,oldx): raise ValueError('Preprocessor reload mismatch')
        with np.load(out/f'{split}_predictions.npz',allow_pickle=False) as saved:
            for model,predictor in predictors.items():
                p=predictor(x); error=float(np.max(np.abs(saved[model]-p)))
                original_score=scores(y,saved[model],w); measured=scores(y,p,w)
                score_error=abs(original_score['brier']-measured['brier'])
                if error>1e-7 or score_error>1e-9: raise ValueError('Checkpoint prediction or score mismatch')
                verification.append(dict(split=split,model=model,max_prediction_difference=error,brier_difference=score_error,checked_rows=len(x),passed=True))
                metrics.append(dict(split=split,model=model,horizon=90,**measured))
                bins=np.minimum((p*10).astype(int),9)
                for b in range(10):
                    ix=(bins==b)&(w>0)
                    if ix.any(): calibration.append(dict(split=split,model=model,horizon=90,bin=b,n=int(ix.sum()),
                        predicted=float(np.average(p[ix],weights=w[ix])),observed=float(np.average(y[ix],weights=w[ix]))))
                if model!='AJ':
                    delta=w*((y-p)**2-(y-saved['AJ'])**2)
                    boots.append(dict(split=split,model=model,reference='AJ',horizon=90,**bootstrap_delta(parts[split].care_id,delta)))
                before=time.monotonic(); rows=grouped_importance(x,y,w,predictor,groups,repeats=args.repeats)
                importance.extend(dict(split=split,model=model,horizon=90,**r) for r in rows)
                print(dict(stage='importance_complete',split=split,model=model,seconds=round(time.monotonic()-before,2)),flush=True)
    for name,rows in [('metrics',metrics),('calibration_bins',calibration),('paired_cluster_bootstrap',boots),('prediction_verification',verification)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
    pd.DataFrame(importance).drop(columns='deltas').to_csv(out/'permutation_importance.csv',index=False)
    if sha256(args.data)!=data_hash or sha256(args.manifest)!=manifest_hash: raise ValueError('Source data changed during run')
    if any(sha256(ROOT/p)!=h for p,h in source_hashes.items()): raise ValueError('Source code changed during run')
    import sklearn
    execution=dict(started_at=started,completed_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),elapsed_seconds=time.monotonic()-start,
        device='cpu',threads=args.threads,seeds=3,python=platform.python_version(),numpy=np.__version__,torch=torch.__version__,sklearn=sklearn.__version__,
        source_sha256=source_hashes,checkpoint_roundtrip='all evaluation rows passed',source_files_unchanged=True)
    write_json(out/'run.json',execution)
    report=dict(schema_version='science-models-v1',meta=dict(experiment='notebook90-independent-v1',source_version='lifecycle-v1',run_path=str(out.relative_to(ROOT)),
        generated_at=execution['completed_at'],horizon=90,repeats=args.repeats,seed=20261220,data_sha256=data_hash,manifest_sha256=manifest_hash,
        split_counts=audit['split']['counts'],source_rows=audit['population']['master_rows'],eligible_rows=audit['population']['primary_eligible'],
        final_train=len(final),feature_count=len(features.names),cutoffs=cutoffs,method='Grouped permutation; full heldout cohorts; IPCW Brier increase',
        interval='Permutation SD/range, not a population confidence interval',elapsed_seconds=execution['elapsed_seconds'],
        reproduce='OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 .venv-research/bin/python -m research.notebook_model_export --results results/notebook90_new_run --output results/notebook_exploration_archive/science_models.json',
        model_comparison_scope='Independent 90-day structured-input experiment; not pooled with previous CPU or ongoing multimodal results'),
        performance=metrics,importance=importance,verification=verification,feature_groups=[{k:v for k,v in g.items() if k!='indices'} for g in groups],
        history=history,selection=selected,selection_baselines=tuning,protocol=protocol,run=execution,model_labels=LABELS,
        calibration_bins=calibration,paired_cluster_bootstrap=boots,seed_metrics=seed_metrics,
        limitations=['실제 사건일 대신 최종 수정일을 사용한 후향적 대리 목표입니다.',
            '입소 당시 피처 버전은 검증되지 않았으며 이미 살펴본 과거 평가 기간을 재사용합니다.',
            '별도 90일 정형 실험입니다. 기존 CPU·멀티모달 실험과 수치·분할·학습량을 혼합하지 않습니다.',
            '중요도는 고정된 학습 모델의 예측 의존도이며 인과효과나 입양 촉진 효과가 아닙니다.',
            '상관된 피처는 서로 정보를 대체할 수 있고, 섞은 조합은 현실에 드물 수 있습니다.',
            '반복 표준편차·범위는 섞기 무작위성만 나타내며 표본·재학습 신뢰구간이 아닙니다.',
            '중요도 확인 이후 테스트 자료에 맞춰 피처 선택·모델 재튜닝을 하지 않았습니다.',
            '기준 모델은 각 1회, 신경망은 3개 seed 확률 평균입니다. 모델 계열별 계산 예산은 다릅니다.',
            '이번 실험에는 확률 보정·텍스트·사진을 사용하지 않았습니다. 검열 독립성 가정도 필요합니다.'],
        code=[dict(title='학습 전용 전처리',source=inspect.getsource(TabularFeatures)),
              dict(title='실제 모델 학습·선택·재학습 과정',source=inspect.getsource(run_experiment)),
              dict(title='피처 그룹 정의',source=inspect.getsource(feature_groups)),
              dict(title='그룹 단위 섞기',source=inspect.getsource(permute_group)),
              dict(title='IPCW Brier 기반 중요도',source=inspect.getsource(grouped_importance))])
    report=plain(report); write_json(out/'science_models.json',report)
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); write_json(args.output,report)
    print(dict(stage='complete',elapsed_seconds=execution['elapsed_seconds'],output=str(args.output)),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'data/private_snapshots/lifecycle-2026-12-20/episodes.csv.gz')
    parser.add_argument('--manifest',type=Path,default=ROOT/'data/private_snapshots/lifecycle-2026-12-20/split_manifest.csv.gz')
    parser.add_argument('--audit',type=Path,default=ROOT/'results/lifecycle_20261220/data_audit.json')
    parser.add_argument('--results',type=Path,default=ROOT/'results/notebook_models_20261220')
    parser.add_argument('--output',type=Path,default=ROOT/'results/notebook_exploration_archive/science_models.json')
    parser.add_argument('--repeats',type=int,default=5); parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--epochs',type=int,default=30)
    args=parser.parse_args()
    if args.repeats<2 or args.threads<1 or args.epochs<1: parser.error('Positive run settings required, repeats >= 2')
    with threadpool_limits(limits=args.threads): run_experiment(args)

if __name__=='__main__': main()
