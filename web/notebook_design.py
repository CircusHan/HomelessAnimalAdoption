"""Editorial presentation for the public research notebook.

No external assets or network requests. All findings are derived from the same
public aggregate report used by the notebook's tables and downloads.
"""
from __future__ import annotations

from html import escape
import math

import streamlit as st

# Retained name for existing chart imports; the notebook accent is blue.
FOREST = '#245dc1'
INK = '#202936'
PAPER = '#ffffff'
PALETTE = ['#245dc1', '#64748b', '#0f86b5', '#7c6bb0', '#9ba7b8', '#324e73']


def inject_design():
    """Style this page's native Streamlit controls without hiding app controls."""
    st.html('''<style>
    :root{--nb-ink:#202936;--nb-accent:#245dc1;--nb-muted:#647184;--nb-line:#e2e7ee;--nb-paper:#ffffff;--nb-surface:#f6f8fb;--nb-secondary:#475569}
    .stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:#ffffff!important;color:#202936!important;--primary-color:#245dc1;--background-color:#ffffff;--secondary-background-color:#f5f7fa;--text-color:#202936}
    [data-testid="stHeader"]{background:rgba(255,255,255,.96)!important}
    [data-testid="stMainBlockContainer"],[data-testid="stMarkdownContainer"],[data-testid="stHeadingWithActionElements"]{color:#202936}
    [data-testid="stMarkdownContainer"] a{color:#245dc1}
    [data-testid="stMetricValue"],[data-testid="stMetricLabel"],[data-testid="stExpander"] summary{color:#202936}
    [data-baseweb="select"]>div,[data-baseweb="input"],[data-baseweb="textarea"],[data-baseweb="base-input"]{background:#f8fafc!important;color:#202936!important;border-color:#dbe2eb!important}
    [data-baseweb="select"] input,[data-baseweb="input"] input,[data-baseweb="textarea"] textarea{color:#202936!important}
    [data-baseweb="popover"] [role="listbox"],[data-baseweb="popover"] ul{background:#ffffff!important;color:#202936!important}
    [data-baseweb="popover"] li{color:#202936!important}
    [data-baseweb="tag"]{background:#eaf0f9!important;color:#244d87!important}
    [data-testid="stCodeBlock"],[data-testid="stCodeBlock"]>div,[data-testid="stCodeBlock"] pre{background:#f7f9fc!important;border-color:#e2e7ee!important}
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button,[data-testid="stLinkButton"] a{background:#ffffff;border-color:#d5deeb;color:#334155}
    [data-testid="stButton"] button:hover,[data-testid="stDownloadButton"] button:hover,[data-testid="stLinkButton"] a:hover{border-color:#9db1d1;color:#245dc1;background:#f7f9fc}
    [data-testid="stAlert"]{background:#f5f7fb!important;border:1px solid #e1e6ef!important;color:#334155!important}
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"]{color:#334155!important}
    [data-testid="stAlert"] svg{color:#5e7599!important}
    [data-testid="stSelectSlider"] [role="slider"],[data-testid="stSlider"] [role="slider"]{background:#245dc1!important;border-color:#245dc1!important}
    [data-testid="stDataFrame"]{--gdg-bg-cell:#ffffff;--gdg-bg-header:#f5f7fa;--gdg-text-dark:#202936;--gdg-border-color:#e2e7ee}
    [data-testid="stMainBlockContainer"]{max-width:1192px;padding:2.6rem 3.4rem 5rem}
    [data-testid="stMainBlockContainer"] p,[data-testid="stMainBlockContainer"] li{line-height:1.8;word-break:keep-all;overflow-wrap:anywhere}
    [data-testid="stMainBlockContainer"] h1{font-family:"Apple SD Gothic Neo","Malgun Gothic",sans-serif;font-size:3.2rem;font-weight:720;line-height:1.18;letter-spacing:-.065em;color:var(--nb-ink);max-width:850px;padding:.7rem 0 1rem;word-break:keep-all;overflow-wrap:normal}
    [data-testid="stMainBlockContainer"] h2{font-size:1.8rem;line-height:1.35;letter-spacing:-.045em;font-weight:680;padding:.25rem 0 .5rem;word-break:keep-all;scroll-margin-top:5rem}
    [data-testid="stMainBlockContainer"] h3{font-size:1.2rem;line-height:1.45;letter-spacing:-.025em;font-weight:650;padding-top:1.2rem;word-break:keep-all}
    [data-testid="stCaptionContainer"]{color:var(--nb-muted)}
    [data-testid="stCaptionContainer"] p{font-size:.82rem;line-height:1.7}
    [data-testid="stMainBlockContainer"] hr{border-color:var(--nb-line);margin:2.7rem 0 1.1rem}
    [data-testid="stSidebar"]{border-right:1px solid var(--nb-line);background:#f7f9fc}
    [data-testid="stSidebarUserContent"]{padding-top:2rem}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a{color:#475569;text-decoration:none;font-size:.86rem;line-height:1.65;display:block;padding:.12rem .4rem;border-radius:5px}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a:hover{background:#e9eef6;color:#1d4e9d}
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] a:focus-visible,.nb-jump:focus-visible,.nb-finding:focus-visible{outline:3px solid #64748b;outline-offset:4px}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p{font-size:.72rem;letter-spacing:.05em}
    [data-testid="stMetric"]{border:1px solid var(--nb-line);border-top:2px solid #cad6e7;background:#ffffff;border-radius:7px;padding:1.15rem 1.2rem;min-height:118px}
    [data-testid="stMetricLabel"]{color:var(--nb-muted);font-size:.8rem}
    [data-testid="stMetricValue"]{font-variant-numeric:tabular-nums;font-size:1.85rem;font-weight:650;letter-spacing:-.055em;line-height:1.4}
    [data-testid="stMetricDelta"]{font-size:.75rem}
    [data-testid="stDataFrame"]{border:1px solid var(--nb-line);border-radius:8px;overflow:hidden}
    [data-testid="stExpander"]{border-color:var(--nb-line);border-radius:7px;background:#ffffff}
    [data-testid="stExpander"] summary{font-weight:550}
    [data-testid="stAlert"]{border-radius:8px;line-height:1.7}
    [data-testid="stSelectbox"] label,[data-testid="stSelectSlider"] label{font-weight:600;color:#334155}
    [data-testid="stButton"] button,[data-testid="stDownloadButton"] button,[data-testid="stLinkButton"] a{border-radius:7px;font-weight:550}
    [data-testid="stMainBlockContainer"] [data-testid="stVerticalBlockBorderWrapper"]>div{border-color:var(--nb-line)}
    .nb-edition{display:flex;align-items:center;justify-content:space-between;gap:1rem;border-top:2px solid #29364a;border-bottom:1px solid var(--nb-line);padding:.9rem 0;color:var(--nb-muted);font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.68rem;line-height:1.5;letter-spacing:.1em}
    .nb-edition strong{font-family:"Apple SD Gothic Neo","Malgun Gothic",sans-serif;color:var(--nb-accent);font-size:1rem;letter-spacing:-.04em}
    .nb-dek{max-width:740px;margin:0 0 1.05rem;color:#526174;font-size:1.06rem;line-height:1.85;word-break:keep-all}
    .nb-badges{display:flex;gap:.5rem;flex-wrap:wrap;margin:0 0 1.35rem}
    .nb-badge{border:1px solid var(--nb-line);padding:.3rem .65rem;border-radius:4px;color:#526174;font-size:.72rem;line-height:1.5;background:#f8fafc}
    .nb-badge:first-child{color:#245dc1;background:#eff4fc;border-color:#dce6f6}
    .nb-route{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:0;margin:.1rem 0 1.7rem;border:1px solid var(--nb-line);border-radius:9px;overflow:hidden;background:#ffffff}
    .nb-jump{display:flex;flex-direction:column;gap:.25rem;text-decoration:none!important;color:var(--nb-accent)!important;padding:1rem 1.15rem;border-right:1px solid var(--nb-line);transition:background .15s}
    .nb-jump:last-child{border-right:0}.nb-jump:hover{background:#f3f6fb}
    .nb-jump small{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#7a8798;font-size:.65rem;letter-spacing:.06em}
    .nb-jump span{font-size:.85rem;font-weight:650;letter-spacing:-.025em}
    .nb-jump em{font-size:.68rem;color:#667589;line-height:1.5;font-style:normal}
    .nb-summary-label{display:flex;align-items:baseline;justify-content:space-between;gap:1rem;margin:1.45rem 0 .8rem;color:var(--nb-accent);font-size:.88rem;font-weight:650;letter-spacing:-.02em}
    .nb-summary-label small{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#7a8798;font-size:.64rem;font-weight:400;letter-spacing:.07em}
    .nb-findings{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:.8rem;margin:0 0 .4rem}
    .nb-finding{display:block;text-decoration:none!important;background:#ffffff;border:1px solid #e2e7ee;border-radius:8px;padding:1.25rem 1.25rem 1rem;color:var(--nb-ink)!important}
    .nb-finding:nth-child(2),.nb-finding:nth-child(3){background:#ffffff;border-color:#e2e7ee}
    .nb-finding:hover{border-color:#a8b9d2;background:#fbfcfe}
    .nb-finding-kicker{font-size:.66rem;letter-spacing:.06em;color:#64748b;margin-bottom:.75rem}
    .nb-finding-value{font-size:1.48rem;font-weight:650;letter-spacing:-.055em;line-height:1.35;word-break:keep-all}
    .nb-finding-text{font-size:.78rem;color:#5b687b;line-height:1.75;word-break:keep-all;margin-top:.5rem}
    .nb-finding-link{font-size:.7rem;font-weight:600;color:#245dc1;margin-top:.8rem}
    .nb-note{margin:1rem 0 .25rem;border-left:2px solid #b9c6d9;padding:.25rem 0 .25rem .85rem;color:#5b687b;font-size:.78rem;line-height:1.8;word-break:keep-all}
    .nb-section-label{display:flex;align-items:center;gap:.7rem;color:#6b7b91;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.67rem;letter-spacing:.12em;margin:.15rem 0 .2rem}
    .nb-section-number{display:inline-flex;align-items:center;justify-content:center;border:1px solid #d5deeb;border-radius:50%;width:1.8rem;height:1.8rem;color:#46638b;letter-spacing:0;font-size:.67rem}
    .nb-sidebar-brand{font-size:1.7rem;font-weight:700;letter-spacing:-.07em;color:#245dc1;line-height:1.1}
    .nb-sidebar-brand span{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.58rem;letter-spacing:.12em;font-weight:400;display:block;margin-top:.65rem;color:#64748b}
    @media(max-width:1050px){[data-testid="stMainBlockContainer"]{padding-left:2rem;padding-right:2rem}.nb-jump{padding:.85rem .8rem}.nb-jump em{display:none}[data-testid="stMetricValue"]{font-size:1.55rem}}
    @media(max-width:700px){
      [data-testid="stMainBlockContainer"]{padding:1.2rem 1.15rem 3rem}
      [data-testid="stMainBlockContainer"] h1{font-size:2.35rem;line-height:1.23;max-width:530px;padding:.65rem 0 .7rem}
      [data-testid="stMainBlockContainer"] h2{font-size:1.55rem}
      [data-testid="stMainBlockContainer"] hr{margin:2rem 0 1rem}
      .nb-edition{font-size:.56rem;gap:.5rem;letter-spacing:.045em;padding:.7rem 0}.nb-edition strong{font-size:.9rem}.nb-edition-detail{display:none}
      .nb-dek{font-size:.95rem;line-height:1.8;margin-bottom:.8rem}
      .nb-badges{gap:.35rem;margin-bottom:1rem}.nb-badge{font-size:.63rem;padding:.25rem .5rem}
      .nb-route{grid-template-columns:repeat(5,minmax(0,1fr));margin-bottom:1.25rem}.nb-jump{padding:.75rem .35rem;gap:.2rem;text-align:center}.nb-jump small{font-size:.55rem}.nb-jump span{font-size:.72rem;white-space:nowrap}
      .st-key-notebook_metrics [data-testid="stHorizontalBlock"]{flex-wrap:wrap;gap:.7rem}
      .st-key-notebook_metrics [data-testid="stColumn"]{min-width:calc(50% - .5rem)!important;flex:1 1 calc(50% - .5rem)!important}
      [data-testid="stMetric"]{min-height:105px;padding:.8rem 1rem}[data-testid="stMetricValue"]{font-size:1.65rem}
      .nb-findings{grid-template-columns:1fr;gap:.6rem}.nb-finding{padding:1rem 1.1rem}.nb-finding-kicker{margin-bottom:.4rem}.nb-finding-value{font-size:1.25rem}.nb-finding-text{margin-top:.3rem}.nb-finding-link{margin-top:.4rem}
      .nb-summary-label small{display:none}
    }
    @media(prefers-reduced-motion:reduce){.nb-jump{transition:none}}
    </style>''')


def render_hero(report: dict):
    """Native accessible page title and metrics, plus a responsive reading route."""
    meta = report['meta']
    st.html('''<div class="nb-edition"><strong>곁 <span aria-hidden="true">/</span> RESEARCH</strong><span>DATA SCIENCE NOTEBOOK</span><span class="nb-edition-detail">VOL. 01 &nbsp; · &nbsp; 2026.12.20</span></div>''')
    st.title('데이터에서, 예측의 근거까지')
    st.html('''<p class="nb-dek">현실 데이터의 노이즈에서 시작하는 모델링.<br>무엇을 고쳤는지, 왜 이 학습 설계를 택했는지, 결과를 어떻게 검증했는지 근거를 따라갑니다.</p>
    <div class="nb-badges"><span class="nb-badge">국내 유기동물 · 재수집 고정본</span><span class="nb-badge">데이터 문제 → 설계 근거 → 결과 검증</span><span class="nb-badge">공개 집계 · 코드와 함께 읽기</span></div>
    <nav class="nb-route" aria-label="분석 과정 바로가기">
      <a class="nb-jump" href="#source"><small>01 / UNDERSTAND</small><span>데이터 이해</span><em>출처와 분포 탐색</em></a>
      <a class="nb-jump" href="#cleaning"><small>02 / PREPARE</small><span>문제와 정제</span><em>처리 규칙과 변화</em></a>
      <a class="nb-jump" href="#training"><small>03 / TRAIN</small><span>모델 학습</span><em>전처리와 학습 곡선</em></a>
      <a class="nb-jump" href="#model-comparison"><small>04 / EVALUATE</small><span>성능 비교</span><em>같은 기준의 시험</em></a>
      <a class="nb-jump" href="#predictive-features"><small>05 / EXPLAIN</small><span>예측의 근거</span><em>실제 피처 기여</em></a>
    </nav>''')
    total = meta['source_rows']
    with st.container(key='notebook_metrics'):
        a, b, c, d = st.columns(4)
        a.metric('전체 원자료', f'{total:,}건')
        b.metric('시간 분석 적격', f"{meta['eligible_rows']:,}건")
        c.metric('시간 분석 제외', f"{meta['excluded_rows']:,}건")
        d.metric('원자료 보존', f"{meta['clean_rows'] / total:.0%}" if total else '—')
    st.caption('정제는 기록을 지우는 일이 아닙니다. 전체 행을 보존하고, 시간 분석에 쓸 수 있는 기록을 별도로 구분합니다.')


def _finding(kicker, value, description, destination, link_label):
    return (f'<a class="nb-finding" href="#{escape(destination, quote=True)}">'
            f'<div class="nb-finding-kicker">{escape(kicker)}</div>'
            f'<div class="nb-finding-value">{escape(value)}</div>'
            f'<div class="nb-finding-text">{escape(description)}</div>'
            f'<div class="nb-finding-link">{escape(link_label)} <span aria-hidden="true">↗</span></div></a>')


def render_summary(report: dict):
    """Provide a short, linked evidence overview without inventing results."""
    meta = report['meta']
    excluded = meta['excluded_rows']
    fraction = excluded / meta['source_rows'] if meta['source_rows'] else 0
    cards = [_finding('01 / DATA QUALITY', f'{fraction:.1%}에서 드러난 시간 정보 문제',
                      f'{excluded:,}건은 원본에 보존하고 시간 분석에서 제외했습니다. 이 선택이 분포와 대표성에 남긴 영향을 확인합니다.',
                      'comparison', '정제 전후 비교')]
    models = report.get('models') or {}
    performance = models.get('performance', [])
    if performance:
        names = {row['model'] for row in performance}
        horizon = models.get('meta', {}).get('horizon', 90)
        cards.append(_finding('02 / MODEL EVALUATION', f'{horizon}일 · {len(names)}가지 모델',
                              '왜 이 모델을 골랐는지, 어떻게 학습을 통제했는지, 같은 시험에서 어떤 차이가 났는지 함께 확인합니다.',
                              'model-comparison', '모델별 성능 확인'))
    else:
        cards.append(_finding('02 / ASSOCIATION', '연관을 읽고, 해석을 구분',
                              '입양 상태와 함께 달라지는 피처를 탐색합니다. 단변량 연관은 예측 중요도나 인과효과와 다릅니다.',
                              'features', '피처 연관도 보기'))
    importance = [r for r in models.get('importance', [])
                  if r.get('split') == 'test_heldout' and r.get('model') == 'nn_tabular_raw'
                  and isinstance(r.get('delta_mean'), (float, int)) and math.isfinite(r['delta_mean'])]
    positive = [row for row in importance if row['delta_mean'] > 0]
    if positive:
        top = max(positive, key=lambda row: row['delta_mean'])
        cards.append(_finding('03 / PREDICTIVE CONTRIBUTION', str(top.get('label', top['feature'])),
                              f"신경망의 미관측 기관 시험에서 가장 큰 셔플 후 오차 증가: ΔBrier {top['delta_mean']:+.4f}. 다른 모델의 결과도 비교하세요.",
                              'predictive-features', '예측 중요도 살펴보기'))
    else:
        cards.append(_finding('03 / REPRODUCIBILITY', '결과와 코드, 함께 남기기',
                              '같은 공개 집계로 표와 그래프를 다시 실행하는 Jupyter 노트북을 내려받을 수 있습니다.',
                              'reproduce', '코드와 노트북 받기'))
    st.html('<div class="nb-summary-label">먼저 읽는 세 가지 결과 <small>AN EVIDENCE-LED OVERVIEW</small></div>'
            '<div class="nb-findings">' + ''.join(cards) + '</div>'
            '<div class="nb-note">읽기 전 한 가지: 이 자료는 과거 최종 상태와 수정일을 관측한 고정본입니다. '
            '수정일 기반 기간은 검증된 실제 입양 소요시간이 아니며, 아래 평가는 이 기록 체계 안에서의 회고적 실험입니다.</div>')


def section_heading(anchor: str, number: str, title: str, subtitle: str):
    st.divider()
    group = ('DATA & PREPARATION' if int(number) <= 5 else
             'RELATIONSHIPS & INTERPRETATION' if int(number) <= 7 else
             'TRAINING & EVALUATION' if int(number) <= 10 else 'EVIDENCE & REPRODUCTION')
    st.html(f'<div class="nb-section-label"><span class="nb-section-number">{escape(number)}</span>{group}</div>')
    st.header(title, anchor=anchor)
    st.write(subtitle)


def render_sidebar(sections, notebook_bytes: bytes):
    with st.sidebar:
        st.html('<div class="nb-sidebar-brand">곁 · 연구 노트<span>DATA SCIENCE NOTEBOOK</span></div>')
        st.caption('데이터의 시작부터 예측의 근거까지')
        groups = {'01': 'PART I  ·  데이터 읽기', '04': 'PART II  ·  정제와 탐색',
                  '08': 'PART III  ·  학습과 평가', '11': 'PART IV  ·  한계와 재현'}
        for anchor, number, title in sections:
            if number in groups:
                st.caption(groups[number])
            st.markdown(f'[{number}　{title}](#{anchor})')
        st.divider()
        st.download_button('노트북 다운로드 · .ipynb', notebook_bytes,
                           'gyeot_data_science.ipynb', 'application/x-ipynb+json', key='sidebar_notebook', width='stretch')
        st.link_button('← 곁 홈페이지', '?', width='stretch')
        st.caption('2026.12.20 재수집 고정본\n\n공개 집계만 표시합니다.')


def polish_chart(chart):
    """Apply once to a completed chart/layer; use theme=None in st.altair_chart."""
    return (chart.configure(background=PAPER, font='sans-serif')
            .configure_view(stroke=None)
            .configure_axis(labelColor='#5e6d82', titleColor='#334155', labelFontSize=11,
                            titleFontSize=11, titleFontWeight=500, titlePadding=14,
                            labelPadding=7, gridColor='#edf0f5', domain=False, tickColor='#e2e7ee')
            .configure_legend(labelColor='#53637b', titleColor='#334155', labelFontSize=11,
                              titleFontSize=11, titleFontWeight=500, padding=12)
            .configure_title(color=INK, fontSize=14, fontWeight=600, anchor='start', offset=16)
            .configure_range(category=PALETTE))


def reading_guide(reading: str, finding: str, caution: str | None = None):
    """Explain a figure using native, selectable, screen-reader-friendly text.

    Keep each argument to one or two concrete sentences. ``finding`` must be
    computed from the displayed data and should change with its filters.
    """
    with st.container(border=True):
        st.markdown(f'**읽는 법**  \n{reading}')
        st.markdown(f'**이 결과는**  \n{finding}')
        if caution:
            st.caption('해석할 때 · ' + caution)
