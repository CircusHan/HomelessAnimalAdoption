"""Stage 1 — raw public notices -> audited episode table with splits.

Input : data/private_snapshots/notices-2026-12-20/notices.csv  (285,777 dog/cat notices, 51 API fields)
Output: v2/artifacts/episodes.parquet (row-level, private) and v2/results/data_audit.json (aggregates)

Design decisions (see report Sec. 4):
  * end time is not published; the last update day (updTm) of a closed record is used as a proxy.
  * records touched by a nationwide bulk update (one calendar day whose update count exceeds
    BULK_FACTOR x the median day) lose their proxy and are excluded from time-to-event analysis.
  * every transformation that is *learned* (encoders, imputers, vocabularies) lives in the model
    code and is fitted on training rows only; this stage is deterministic row-wise cleaning.
"""
import hashlib, json, re
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data/private_snapshots/notices-2026-12-20/notices.csv'
ART = ROOT / 'v2/artifacts'; RES = ROOT / 'v2/results'

OBSERVED = pd.Timestamp('2026-12-20')          # snapshot day (administrative censoring)
T0 = pd.Timestamp('2025-01-01')                # prediction origin: train < T0 <= test
VALID_START = pd.Timestamp('2024-07-01')
HORIZON = 180                                  # follow-up is truncated here
BULK_FACTOR = 20
CAUSES = ['입양', '반환', '자연사', '안락사', '기증·방사']          # cause codes 1..5 (0 = no event)
STATE2CAUSE = {'종료(입양)': 1, '종료(반환)': 2, '종료(자연사)': 3, '종료(안락사)': 4,
               '종료(기증)': 5, '종료(방사)': 5, '보호중': 0}
COLOR_GROUPS = {'white': '흰|백|화이트|하양|하얀', 'black': '검|흑|블랙|까만|까망', 'brown': '갈|브라운|초코|밤색|고동',
                'yellow': '황|노랑|노란|누렁|골드|크림|베이지|치즈|아이보리', 'gray': '회|그레이|은색|실버|재색',
                'tricolor': '삼색|카오스', 'tabby': '고등어|줄무늬|태비|호피', 'spotted': '얼룩|점박|바둑|젖소|턱시도'}
TEXT_PRIVACY = re.compile(r'https?://\S+|\S+@\S+|\d{2,4}[-)\s]\d{3,4}[-\s]\d{4}|\d{9,}')
# words that describe how the stay ended; rows containing them are flagged, and the words are
# masked in the text ablation because the description can be edited after the outcome.
OUTCOME_WORDS = re.compile(r'입양|분양|반환|귀가|주인|보호자|인계|사망|폐사|자연사|안락사|방사|기증|종료|완료')


def holdout_agency(code: str) -> bool:
    return int(hashlib.sha256(f'gyeot-v2|{code}'.encode()).hexdigest()[:8], 16) % 5 == 0


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame({'animal_id': raw.desertionNo})
    d['intake'] = pd.to_datetime(raw.happenDt, format='%Y%m%d')
    upd = pd.to_datetime(raw.updTm, errors='coerce').dt.normalize()
    d['upd_day'] = upd
    d['state'] = raw.processState
    d['cause_final'] = raw.processState.map(STATE2CAUSE)
    d['agency'] = raw.careRegNo
    d['agency_name'] = raw.careNm
    d['org'] = raw.orgNm
    d['sido'] = raw.orgNm.str.split().str[0]
    d['species'] = raw.upKindNm
    d['breed'] = raw.kindNm
    d['sex'] = raw.sexCd
    d['neuter'] = raw.neuterYn
    # --- age: "2023(년생)" / "2023(60일미만)(년생)"
    birth = pd.to_numeric(raw.age.str.extract(r'^(\d{4})')[0], errors='coerce')
    age = d.intake.dt.year - birth
    d['age_invalid'] = (age < 0) | (age > 30)
    d['age_years'] = age.where(~d.age_invalid)
    d['under_60d'] = raw.age.str.contains('60일미만', na=False).astype(int)
    # --- weight: a single number followed by (Kg); anything else is flagged and set missing
    w = pd.to_numeric(raw.weight.str.extract(r'^\s*(\d*\.?\d+)\s*\(Kg\)\s*$')[0], errors='coerce')
    d['weight_invalid'] = w.isna() | (w < 0.05) | (w > 80)
    d['weight_kg'] = w.where(~d.weight_invalid)
    # --- colour: free text (8k spellings) -> 8 colour-family flags + number of families
    col = raw.colorCd.fillna('')
    for name, pat in COLOR_GROUPS.items():
        d[f'color_{name}'] = col.str.contains(pat).astype(int)
    d['color_n'] = d[[f'color_{k}' for k in COLOR_GROUPS]].sum(axis=1)
    # --- intake calendar and notice lag (days from finding to public notice)
    d['month'] = d.intake.dt.month
    d['dow'] = d.intake.dt.dayofweek
    lag = (pd.to_datetime(raw.noticeSdt, format='%Y%m%d', errors='coerce') - d.intake).dt.days
    d['notice_lag'] = lag.where((lag >= 0) & (lag <= 60))
    # --- shelter load: intakes registered by the same agency in the previous 30 days (known at intake)
    days = (d.intake - pd.Timestamp('2023-01-01')).dt.days.values
    load = np.zeros(len(d))
    for _, idx in d.groupby('agency').indices.items():
        t = np.sort(days[idx])
        load[idx] = np.searchsorted(t, days[idx], 'left') - np.searchsorted(t, days[idx] - 30, 'left')
    d['agency_load_30d'] = load                       # same-day intakes are not counted
    # --- description text (ablation only)
    txt = raw.specialMark.fillna('').str.normalize('NFKC').str.replace(r'\s+', ' ', regex=True).str.strip()
    d['text_outcome_word'] = txt.str.contains(OUTCOME_WORDS)
    d['text'] = txt.str.replace(TEXT_PRIVACY, ' ', regex=True).str.replace(OUTCOME_WORDS, ' ', regex=True)
    d['text_len'] = txt.str.len()
    return d


def add_targets(d: pd.DataFrame) -> pd.DataFrame:
    day_counts = d.upd_day.value_counts()
    bulk_days = day_counts[day_counts > BULK_FACTOR * day_counts.median()].index
    d['bulk_update'] = d.upd_day.isin(bulk_days)
    # agency-level batch edits: >=30 records of one agency closed on one day although their
    # intakes span >=90 days.  Kept in the main analysis, removed in the sensitivity analysis.
    g = d.groupby(['agency', 'upd_day']).intake.agg(['size', lambda s: (s.max() - s.min()).days])
    g.columns = ['n', 'span']
    key = pd.MultiIndex.from_frame(d[['agency', 'upd_day']])
    d['agency_batch'] = ((g.n.reindex(key).values >= 30) & (g.span.reindex(key).values >= 90)) & ~d.bulk_update
    dur = (d.upd_day - d.intake).dt.days
    closed = d.cause_final > 0
    # full-information target (snapshot of 2026-12-20), truncated at HORIZON days
    d['days'] = np.where(closed, dur, (OBSERVED - d.intake).dt.days)
    d['cause'] = np.where(closed & (d.days <= HORIZON), d.cause_final, 0)
    d['follow'] = (OBSERVED - d.intake).dt.days            # potential follow-up under the snapshot
    d['eligible'] = ~d.bulk_update & (d.days >= 0)
    return d, [str(x.date()) for x in bulk_days]


def add_splits(d: pd.DataFrame) -> pd.DataFrame:
    d['holdout_agency'] = d.agency.map(holdout_agency)
    split = np.where(d.intake < VALID_START, 'train', np.where(d.intake < T0, 'valid', 'test'))
    split = np.where(d.holdout_agency & (d.intake < T0), 'unused', split)
    d['split'] = np.where(d.eligible, split, 'excluded')
    seen = set(d.loc[d.split.isin(['train', 'valid']), 'agency'])
    d['agency_seen'] = d.agency.isin(seen)
    d.loc[d.split == 'test', 'split'] = np.where(d.loc[d.split == 'test', 'agency_seen'], 'test_seen', 'test_unseen')
    return d


def main():
    raw = pd.read_csv(RAW, dtype=str)
    assert raw.desertionNo.is_unique
    d = clean(raw)
    d, bulk_days = add_targets(d)
    d = add_splits(d)
    ART.mkdir(exist_ok=True, parents=True); RES.mkdir(exist_ok=True, parents=True)
    d.to_parquet(ART / 'episodes.parquet', index=False)
    e = d[d.eligible]
    audit = {
        'source_rows': len(d), 'source_sha256': hashlib.sha256(RAW.read_bytes()).hexdigest(),
        'eligible': int(d.eligible.sum()), 'bulk_update_days': bulk_days,
        'excluded_bulk': int(d.bulk_update.sum()),
        'excluded_by_sido': (d[d.bulk_update].sido.value_counts() / d.sido.value_counts()).dropna().round(4).sort_values(ascending=False).head(4).to_dict(),
        'flags': {k: int(d[k].sum()) for k in ['age_invalid', 'weight_invalid', 'agency_batch', 'text_outcome_word']},
        'split_rows': d.split.value_counts().to_dict(),
        'split_agencies': d.groupby('split').agency.nunique().to_dict(),
        'final_state': d.state.value_counts().to_dict(),
        'cause180_by_split': {s: (g.cause.map(dict(enumerate(['180일 내 미종료'] + CAUSES))).value_counts(normalize=True).round(4).to_dict())
                              for s, g in e.groupby('split')},
        'adoption_before_notice_end': float(((raw.processState == '종료(입양)') & (pd.to_datetime(raw.updTm).dt.normalize() < pd.to_datetime(raw.noticeEdt, format='%Y%m%d', errors='coerce'))).sum() / (raw.processState == '종료(입양)').sum()),
        'duration_quantiles_closed': e[e.cause_final > 0].groupby('state').days.quantile([.25, .5, .75, .9]).unstack().round(0).to_dict('index'),
        'beyond_180d_share_closed': float((e[e.cause_final > 0].days > HORIZON).mean()),
        'neuter_Y_by_state': d.groupby('state').neuter.apply(lambda s: (s == 'Y').mean()).round(3).to_dict(),
        'missing': {c: float(e[c].isna().mean().round(4)) for c in ['age_years', 'weight_kg', 'notice_lag']},
        'species': e.species.value_counts().to_dict(),
    }
    (RES / 'data_audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=1))
    print(json.dumps(audit, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
