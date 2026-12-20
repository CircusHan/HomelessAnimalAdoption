"""Publish aggregate-only notebook data. Run: python -m research.notebook_export.

No individual records, identifiers, shelter identities, narrative or photo URLs
are exported. Raw comparisons use preserved numeric source fields, not new input.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime
import hashlib
import inspect
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MASTER = ROOT / 'data/private_snapshots/lifecycle-2026-12-20/episodes.csv.gz'
DEFAULT_AUDIT = ROOT / 'results/lifecycle_20261220/data_audit.json'
DEFAULT_FIELDS = ROOT / 'results/lifecycle_20261220/feature_audit.csv'
DEFAULT_OUTPUT = ROOT / 'web/data/science_notebook.json'
MIN_GROUP = 30
LABELS = dict(age_years='나이(년)', weight_kg='체중(kg)', duration_days='수정일 기반 관측기간(일)',
              animal_type='축종', sex='성별', neuter='중성화 상태', outcome_type='최종 상태',
              sido='지역', breed='품종', age_group='나이 구간', weight_group='체중 구간', intake_year='접수 연도')
QUALITY = {
    'age_invalid_future': ('미래 출생 연도', '접수 연도보다 출생 연도가 늦음. 0세로 바꾸지 않고 결측 처리.'),
    'birth_year_missing': ('출생 연도 해석 불가', '원문은 있으나 출생 연도를 해석할 수 없음.'),
    'age_out_of_range': ('연령 범위 초과', '사전 품질 규칙 40세 초과는 결측 처리.'),
    'weight_ambiguous': ('체중에 복수 숫자', '범위 또는 복수 체중을 임의의 한 값으로 바꾸지 않음.'),
    'weight_format_invalid': ('체중 형식 오류', '숫자와 선택적 kg 단위 이외의 형식.'),
    'weight_out_of_range': ('체중 범위 오류', '0.05–80kg 밖은 결측. 생물학적 한계를 증명하는 기준은 아님.'),
    'bulk_update': ('일괄 수정 의심', '수정일별 건수가 날짜별 중앙값의 5배 초과. 시간 분석에서만 제외.'),
    'same_day_proxy': ('접수·수정 같은 날짜', '계산상 관례로 0.5일을 부여. 실제 반나절을 의미하지 않음.'),
    'text_outcome_flag': ('설명문 결과 단어', '입양·반환·자연사 등 결과 단어를 포함. 입력 시점 누수 가능성을 표시.'),
    'text_privacy_redacted': ('설명문 개인정보 패턴', '규칙 기반 가림은 익명성을 보증하지 않음. 문장은 공개하지 않음.'),
    'text_available': ('설명문 존재', '정제 후 비어 있지 않은 설명문. 공개 산출물에는 문장 미포함.'),
    'care_code_fallback': ('기관 코드 대체', '코드 부재 시 별도 분할키 사용. 현재 자료에서는 0건.'),
}
NUMERIC = ['age_years', 'weight_kg', 'duration_days']
SELECT = ['animal_id', 'intake_time', 'animal_type', 'breed', 'sex', 'neuter', 'sido',
          'outcome_type', 'age_years', 'weight_kg', 'duration_days', 'raw_age', 'raw_weight',
          'raw_duration_days', 'primary_eligible', 'adopted']

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def plain(value):
    if isinstance(value, dict): return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [plain(v) for v in value]
    if isinstance(value, np.generic): return plain(value.item())
    if isinstance(value, float) and not np.isfinite(value): return None
    if value is pd.NA: return None
    return value

def bool_values(series):
    values = series.astype('string').str.lower().map({'true': True, 'false': False, '1': True, '0': False})
    if (series.notna() & values.isna()).any(): raise ValueError('Invalid boolean field')
    return values.astype('boolean').fillna(False).astype(bool)

def wilson_interval(successes, n, z=1.959963984540054):
    """Descriptive 95% binomial interval; shelter clusters are not adjusted."""
    if n <= 0 or successes < 0 or successes > n: raise ValueError('Invalid binomial counts')
    p = successes / n
    scale = 1 + z*z / n
    centre = (p + z*z / (2*n)) / scale
    half = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / scale
    return max(0., centre-half), min(1., centre+half)

def cramers_v(table):
    """Bias-corrected categorical association, not predictive importance."""
    values = np.asarray(table, dtype=float)
    values = values[values.sum(1) > 0][:, values.sum(0) > 0]
    n = values.sum()
    r, k = values.shape
    if n <= 1 or min(r, k) < 2: return 0.
    phi2 = chi2_contingency(values, correction=False)[0] / n
    corrected = max(0., phi2 - ((k-1)*(r-1))/(n-1))
    denominator = min(k - (k-1)**2/(n-1) - 1, r - (r-1)**2/(n-1) - 1)
    return float(np.sqrt(corrected/denominator)) if denominator > 0 else 0.

def raw_numeric(d):
    """Parsed-before-quality-screen values; ambiguous strings stay missing."""
    birth = pd.to_numeric(d.raw_age.astype('string').str.extract(r'(?<!\d)((?:19|20)\d{2})(?!\d)', expand=False), errors='coerce')
    weight = d.raw_weight.astype('string').str.extract(
        r'^\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\(\s*[kK][gG]\s*\)|[kK][gG])?\s*$', expand=False)
    return pd.DataFrame(dict(age_years=pd.to_datetime(d.intake_time).dt.year-birth,
        weight_kg=pd.to_numeric(weight, errors='coerce'), duration_days=pd.to_numeric(d.raw_duration_days, errors='coerce')))

def summarize_numeric(df, cohort):
    rows = []
    for field in NUMERIC:
        s = pd.to_numeric(df[field], errors='coerce').astype(float)
        rows.append(dict(cohort=cohort, feature=field, label=LABELS[field], count=int(s.count()),
            missing=int(s.isna().sum()), mean=s.mean(), std=s.std(), min=s.min(), p25=s.quantile(.25),
            median=s.median(), p75=s.quantile(.75), max=s.max()))
    return rows

def numeric_distributions(df, cohort):
    specs = {
        'age_years': ([-np.inf,-.001,.999,2.999,5.999,9.999,40,np.inf], ['0세 미만','0세','1–2세','3–5세','6–9세','10–40세','40세 초과']),
        'weight_kg': ([-np.inf,.049999,.99999,2.99999,4.99999,9.99999,19.99999,40,80,np.inf], ['0.05kg 미만','0.05–1kg 미만','1–3kg 미만','3–5kg 미만','5–10kg 미만','10–20kg 미만','20–40kg','40–80kg','80kg 초과']),
        'duration_days': ([-np.inf,-.001,0,7,30,90,180,365,730,np.inf], ['음수','0일','0–7일','7–30일','30–90일','90–180일','180–365일','365–730일','730일 초과']),
    }
    rows = []
    for field, (bins, labels) in specs.items():
        values = pd.to_numeric(df[field], errors='coerce')
        counts = pd.cut(values, bins=bins, labels=labels, include_lowest=True).value_counts(sort=False)
        rows.extend(dict(cohort=cohort, feature=field, bin=str(label), count=int(count)) for label,count in counts.items())
        rows.append(dict(cohort=cohort, feature=field, bin='결측', count=int(values.isna().sum())))
    return rows

def grouped_features(d):
    return {
        'animal_type': d.animal_type.fillna('미상'),
        'sex': d.sex.map({'M':'수컷','F':'암컷','Q':'미상'}).fillna('미상'),
        'neuter': d.neuter.map({'Y':'중성화','N':'미중성화','U':'미상'}).fillna('미상'),
        'sido': d.sido.fillna('미상'),
        'age_group': pd.cut(d.age_years,[-.001,.999,2.999,5.999,9.999,np.inf],labels=['0세','1–2세','3–5세','6–9세','10세 이상']).astype('string').fillna('결측'),
        'weight_group': pd.cut(d.weight_kg,[0,.99999,2.99999,4.99999,9.99999,19.99999,np.inf],labels=['1kg 미만','1–3kg 미만','3–5kg 미만','5–10kg 미만','10–20kg 미만','20kg 이상']).astype('string').fillna('결측'),
        'intake_year': pd.to_datetime(d.intake_time).dt.year.astype(str),
    }

def associations(d):
    """Final-state prevalence over all frozen rows; not time-to-event risk."""
    rates, ranking = [], []
    for field, values in grouped_features(d).items():
        counts = values.value_counts()
        values = values.where(values.map(counts).ge(MIN_GROUP), '기타(소수 범주 통합)')
        grouped = d.assign(group=values).groupby('group').adopted.agg(['size','sum'])
        for value, row in grouped.iterrows():
            n, successes = int(row['size']), int(row['sum'])
            if n < MIN_GROUP: continue
            lo, hi = wilson_interval(successes,n)
            rates.append(dict(feature=field,label=LABELS[field],value=str(value),n=n,adopted=successes,rate=successes/n,ci_low=lo,ci_high=hi))
        ranking.append(dict(feature=field,label=LABELS[field],effect_size=cramers_v(pd.crosstab(values,d.adopted)),
            method='bias-corrected Cramér’s V',n=len(d),caveat='최종 상태와의 단변량 관련도. 예측 중요도·인과 효과가 아니며 교란과 기록시점 누수 미조정.'))
    return rates, sorted(ranking,key=lambda x:-x['effect_size'])

def field_dictionary(fields):
    labels = dict(desertionNo='공고 ID',happenDt='접수 날짜',updTm='최종 수정시각',processState='최종 처리 상태',
        age='원본 연령',weight='원본 체중',specialMark='설명문',careRegNo='기관 코드',careNm='기관명',
        careTel='기관 전화',careAddr='기관 주소',careOwnerNm='기관 담당자',happenPlace='발견 장소',rfidCd='RFID',
        endReason='종료 사유',upKindNm='축종',kindNm='품종',colorCd='털색',sexCd='성별',neuterYn='중성화',orgNm='관할 지역')
    descriptions = dict(candidate_retrospective_input='후향적 입력 후보. 입소 당시 값인지 미검증.',
        label_or_audit_only='결과/시간 대리 타깃 또는 감사 전용. 모델 입력 제외.',
        private_excluded='연락처·주소·식별 정보. 모델 입력 및 공개 표본 제외.',
        agency_split_only='기관 간 분할에만 사용. 공개 개별 코드·모델 입력 제외.',
        shared_guidance_excluded='기관 공통 안내. 동물 고유 특징으로 사용하지 않음.',
        image_reference_only='사진 연결 주소. 파일 확보와 입소시점 가용성은 별도 확인.',
        audit_or_link_only='출처 확인 또는 연결용. 직접 입력으로 선정하지 않음.')
    rows = []
    for row in fields.to_dict('records'):
        field, role = row['field'],row['role']
        if field in {'careTel','careAddr','careOwnerNm','happenPlace','rfidCd'}: role='private_excluded'
        elif field == 'careRegNo': role='agency_split_only'
        elif field.startswith(('adptn','srvc')): role='shared_guidance_excluded'
        rows.append(dict(field=field,label=labels.get(field,field),role=role,description=descriptions.get(role,'감사용'),
            missing=int(row['missing_or_whitespace']),missing_fraction=float(row['missing_fraction']),distinct=int(row['distinct_including_blank'])))
    return rows

def build_report(d,audit,fields):
    d=d.copy(); d['primary_eligible']=bool_values(d.primary_eligible)
    expected=audit['population']
    if len(d)!=expected['master_rows'] or d.animal_id.nunique()!=len(d): raise ValueError('Frozen master row/unique ID counts do not match audit')
    if int(d.primary_eligible.sum())!=expected['primary_eligible']: raise ValueError('Eligibility count does not match audit')
    if d.adopted.isna().any() or not d.adopted.isin([0,1]).all(): raise ValueError('Unknown final outcome cannot enter prevalence analysis')
    if not d.outcome_type.isin(['입양','반환','기증','방사','자연사','안락사','보호중']).all(): raise ValueError('Unknown final outcome cannot enter prevalence analysis')
    if 'rows' in fields and not fields.rows.eq(len(d)).all(): raise ValueError('Field audit population differs from master')
    raw=raw_numeric(d)
    descriptive,distributions,categorical=[],[],[]
    for cohort,frame in {'raw':raw,'clean_all':d,'eligible':d[d.primary_eligible]}.items():
        descriptive.extend(summarize_numeric(frame,cohort)); distributions.extend(numeric_distributions(frame,cohort))
        if cohort=='raw': continue
        for field in ['animal_type','sex','neuter','outcome_type','sido','breed']:
            values=frame[field].fillna('결측'); counts=values.value_counts()
            values=values.where(values.map(counts).ge(MIN_GROUP),'기타(소수 범주 통합)')
            categorical.extend(dict(cohort=cohort,feature=field,value=str(value),count=int(count)) for value,count in values.value_counts().items())
    rates,ranking=associations(d)
    correlations=[]
    for left in NUMERIC:
        for right in NUMERIC:
            valid=d.loc[d.primary_eligible,list(dict.fromkeys([left,right]))].dropna()
            coefficient=(valid[left].corr(valid[right],method='spearman') if len(valid)>1 and valid[left].nunique()>1 and valid[right].nunique()>1 else None)
            correlations.append(dict(feature_x=left,feature_y=right,r=coefficient,n=len(valid),cohort='eligible',method='Spearman'))
    source=audit['source']
    quality=[dict(flag=key,label=label,count=int(audit['quality_flags'].get(key,0)),description=description) for key,(label,description) in QUALITY.items()]
    missingness=[]
    for field,source_field in [('age_years','raw_age'),('weight_kg','raw_weight')]:
        missingness.append(dict(field=field,label=LABELS[field],before_missing=int(d[source_field].fillna('').astype(str).str.strip().eq('').sum()),
            parsed_before_missing=int(raw[field].isna().sum()),after_missing=int(d[field].isna().sum()),total=len(d)))
    missingness.append(dict(field='duration_days',label=LABELS['duration_days'],before_missing=int(d.raw_duration_days.isna().sum()),
        parsed_before_missing=int(raw.duration_days.isna().sum()),after_missing=int(d.duration_days.isna().sum()),total=len(d)))
    steps=[
        dict(step='1. 원본 고정',affected=len(d),rule='완료 원본과 SHA-256 고정, 공고 ID 유일성 확인',meaning='원본 전체와 정제 master를 보존'),
        dict(step='2. 연령 해석',affected=int(d.age_years.isna().sum()),rule='접수 연도 − 출생 연도. 음수·40세 초과·해석 불가는 결측',meaning='원문 공란 0건이어도 유효 수치 결측이 생김'),
        dict(step='3. 체중 해석',affected=int(d.weight_kg.isna().sum()),rule='단일 숫자+kg만 허용. 0.05–80kg 밖·모호한 값은 결측',meaning='범위의 첫 숫자나 0kg으로 대체하지 않음'),
        dict(step='4. 시간 라벨 진단',affected=expected['primary_excluded'],rule='최종 수정일을 대리 종료시각으로 표시. 일괄 수정일은 시간 분석에서 제외',meaning='제외군도 master·정적 최종 상태 통계에 보존'),
        dict(step='5. 설명문·출처 분리',affected=audit['quality_flags']['text_privacy_redacted'],rule='개인정보 패턴 가림과 결과 단어 표시. 공개물에는 문장·개별 ID·사진 URL 제외',meaning='가림 후에도 익명성·초기 입력시점 가용성 미보증'),
        dict(step='6. 학습 전 분할',affected=expected['primary_eligible'],rule='시간·기관 코드로 고정 분할. 대체·표준화·어휘는 학습 집합에만 적합',meaning='이 노트북의 EDA 관련도는 예측 중요도가 아님')]
    examples=[
        dict(rule='미래 출생',before='접수 2025년 · 출생 2026년 → 계산 나이 −1',after='age_years = 결측 · age_invalid_future = True',note='규칙 설명용 합성 예시. 실제 행이 아님.'),
        dict(rule='복수 체중',before="weight = '2~3(Kg)'",after='weight_kg = 결측 · weight_ambiguous = True',note='2kg 또는 평균 2.5kg으로 임의 변환하지 않음. 합성 예시.'),
        dict(rule='표준 체중',before="weight = ' 5.0 (Kg) '",after='weight_kg = 5.0',note='단위를 제거하고 숫자로 변환. 합성 예시.'),
        dict(rule='동일 날짜',before='접수일 = 최종 수정일',after='duration_days = 0.5 · same_day_proxy = True',note='일 단위 계산 관례. 실제 소요시간이 아님. 합성 예시.'),
        dict(rule='일괄 수정',before='동일 수정일에 기록이 집중',after='원본 행 보존 · primary_eligible = False',note='시간 분석 적격성만 분리. 합성 예시.'),
        dict(rule='설명문 가림',before='온순함 [예시 연락정보] 입양 완료',after='[연락정보 가림] · text_outcome_flag = True',note='합성 설명문. 실제 문장·연락처는 공개하지 않음.')]
    monthly=d.assign(month=pd.to_datetime(d.intake_time).dt.strftime('%Y-%m')).groupby(['month','animal_type']).size().rename('count').reset_index().to_dict('records')
    meta=dict(title='곁 데이터 사이언스 노트북',created_at=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),source_version=audit['schema_version'],
        observed_start=source['observed_start'],observed_end=source['observed_end'],intake_start=str(pd.to_datetime(d.intake_time).min().date()),intake_end=str(pd.to_datetime(d.intake_time).max().date()),
        source_rows=expected['source_rows'],clean_rows=len(d),eligible_rows=int(d.primary_eligible.sum()),excluded_rows=int((~d.primary_eligible).sum()),species_counts=d.animal_type.value_counts().to_dict(),
        source_sha256=source['sha256'],master_sha256=audit['files']['episodes.csv.gz']['sha256'],raw_fields=len(fields),agency_count=audit['agency_audit']['unique_current_ids'],
        unique_episode_ids=int(d.animal_id.nunique()),duplicate_episode_ids=int(d.animal_id.duplicated().sum()),
        collection_completeness_method=source.get('completeness_method','unknown'),
        final_adopted=int(d.adopted.sum()),final_adopted_fraction=float(d.adopted.mean()),min_group=MIN_GROUP,provider_count_difference=source.get('provider_count_difference'),
        raw_definition='보존한 원문 연령·체중·기간의 수치 해석값. 품질 범위 적용 전이며 문자열 원형 자체와 다름.',
        cohort_labels={'raw':'정제 전 수치 해석','clean_all':'정제 후 전체 보존','eligible':'시간 분석 적격'},
        correlation_population='시간 분석 적격 집합에서 변수쌍별 결측을 제외한 Spearman 순위 상관',
        association_population='전체 고정본의 최종 입양 상태 비율. 입양까지의 누적발생확률·현재 입양 가능률이 아님.',
        interval_note='Wilson 95% 이항 구간은 기술적 지표. 보호소 군집·교란·다중비교·측정오류 미조정.')
    return plain(dict(schema_version='science-notebook-v1',meta=meta,quality=quality,cleaning_steps=steps,descriptive=descriptive,
        distributions=distributions,categorical=categorical,associations=rates,feature_ranking=ranking,correlations=correlations,missingness=missingness,dictionary=field_dictionary(fields),
        region_exclusions=audit['region_exclusions'],monthly=monthly,splits=[dict(split=key,count=value,agencies=audit['split']['agencies'].get(key,0)) for key,value in audit['split']['counts'].items()],
        photos=audit['photos_at_freeze'],examples=examples,code=[dict(title=title,source=inspect.getsource(fn)) for title,fn in [('정제 전 수치 재구성',raw_numeric),('Wilson 95% 구간',wilson_interval),('범주형 관련도: 보정 Cramér’s V',cramers_v),('정적 집단 비교와 관련도',associations)]],
        limitations=['최종 수정일은 실제 입양일·최초 종료일이 검증된 시각이 아닙니다.',
            '정형 값·설명문·사진의 입소 당시 버전 미확인으로 시간순 분할만으로 누수가 해결되지 않습니다.',
            '일괄 수정 제외는 특정 지역에 집중됩니다. 적격 집합을 전국 대표 표본으로 해석하지 않습니다.',
            '피처 순위는 단변량 관련도이며 예측 중요도·인과 효과가 아닙니다.',
            '사진 통계는 2026-12-20 19:39 고정 manifest 기준. 미처리는 사진 부재와 다릅니다.',
            '기존에 살펴본 과거 기간을 재사용하므로 독립 전향 검증이 아닙니다.',
            '2025년은 9월까지만 포함됩니다. 연간 총량을 직접 비교하지 않습니다.']))

def export(master=DEFAULT_MASTER,audit_path=DEFAULT_AUDIT,fields_path=DEFAULT_FIELDS,output=DEFAULT_OUTPUT):
    master,audit_path,fields_path,output=map(Path,(master,audit_path,fields_path,output))
    audit=json.loads(audit_path.read_text())
    if sha256(master)!=audit['files']['episodes.csv.gz']['sha256']: raise ValueError('Master hash does not match frozen audit')
    d=pd.read_csv(master,usecols=SELECT,dtype={'animal_id':'string'},low_memory=False)
    report=build_report(d,audit,pd.read_csv(fields_path))
    duplicate_path=ROOT/Path(audit['source'].get('csv','missing')).parent/'duplicate_audit.json'
    if duplicate_path.exists():
        duplicate_audit=json.loads(duplicate_path.read_text())
        report['meta']['collection_duplicates']={key:duplicate_audit.get(key) for key in
            ['api_total','raw_rows_observed','unique_ids','duplicate_ids_count','duplicate_rows','duplicate_rows_removed','conflicts_found']}
        report['meta']['collection_duplicates_note']='전체 축종 API 원본의 중복 감사. 개·고양이 분석 모집단과 분모가 다릅니다.'
    cleaning_path=ROOT/'research/lifecycle_data.py'
    if cleaning_path.exists():
        cleaning_source=cleaning_path.read_text(encoding='utf-8')
        titles={'weight_values':'원문 → 정제: 체중 형식과 범위',
                'sanitize_text':'원문 → 정제: 설명문 가림',
                'build_episodes':'원문 → 정제: 에피소드·품질 플래그',
                'make_splits':'정제 → 학습·검증·시험 분할'}
        for node in ast.parse(cleaning_source).body:
            if isinstance(node,ast.FunctionDef) and node.name in titles:
                report['code'].append(dict(title=titles[node.name],source=ast.get_source_segment(cleaning_source,node)))
        report['meta']['cleaning_source_sha256']=sha256(cleaning_path)
    report['meta']['raw_reproduce']=(
        'python -m research.lifecycle_data '
        '--notices data/private_snapshots/notices-2026-12-20/notices.csv '
        '--summary data/private_snapshots/notices-2026-12-20/summary.json '
        '--prior data/private_snapshots/report-2026-12-20/animals.csv '
        '--photos data/private_snapshots/report-2026-12-20 '
        '--output data/private_snapshots/lifecycle-notebook-rebuild '
        '--results results/lifecycle-notebook-rebuild')
    report['meta']['reproduce_note']='원본은 비공개 로컬 파일이 필요합니다. 재정제는 새 디렉터리에 실행합니다. 사진 감사는 실행 당시 manifest 기준이므로 고정본과 달라질 수 있습니다.'
    report['code'].append(dict(title='공개 집계 파일 생성',source=inspect.getsource(export)))
    report['meta'].update(audit_sha256=sha256(audit_path),exporter_sha256=sha256(Path(__file__)),reproduce='python -m research.notebook_export')
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    return report

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for flag,default in [('master',DEFAULT_MASTER),('audit',DEFAULT_AUDIT),('fields',DEFAULT_FIELDS),('output',DEFAULT_OUTPUT)]:
        parser.add_argument('--'+flag,type=Path,default=default)
    args=parser.parse_args(); report=export(args.master,args.audit,args.fields,args.output)
    print(f"Exported {report['meta']['source_rows']:,} rows as public aggregates to {args.output}")

if __name__=='__main__': main()
