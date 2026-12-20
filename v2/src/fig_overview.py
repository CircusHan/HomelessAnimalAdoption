"""Figure 1 — system overview (input -> processing -> output), drawn from the audit numbers."""
import json
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

V2 = Path(__file__).resolve().parents[1]
for f in ['malgun.ttf', 'malgunbd.ttf']:
    fm.fontManager.addfont(f'/Applications/Microsoft Word.app/Contents/Resources/DFonts/{f}')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'mathtext.fontset': 'dejavusans'})
N_TESTS = 13
INK, MUTE, LINE = '#1f2933', '#52606d', '#9aa5b1'
FILL = {'in': '#eef2f7', 'proc': '#e6f1ec', 'model': '#fdf1e0', 'out': '#e8eefb', 'syn': '#f3ecfa', 'chk': '#f5f5f5'}


def box(ax, x, y, w, h, title, lines, fill, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.0,rounding_size=0.012', fc=fill, ec=LINE, lw=0.8))
    if tag: ax.text(x + 0.008, y + h - 0.035, tag, fontsize=5.6, color=MUTE, va='top', weight='bold')
    ax.text(x + 0.008, y + h - (0.105 if tag else 0.04), title, fontsize=6.5, color=INK, va='top', weight='bold')
    ax.text(x + 0.008, y + h - (0.215 if tag else 0.15), '\n'.join(lines), fontsize=5.5, color=INK, va='top', linespacing=1.45)


def arrow(ax, a, b, **kw):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=7, lw=0.9, color=MUTE, shrinkA=0, shrinkB=0, **kw))


def main():
    A = json.loads((V2 / 'results/data_audit.json').read_text()); S = json.loads((V2 / 'results/selection.json').read_text())
    fig = plt.figure(figsize=(6.0, 2.05)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    w, h, y, gap = 0.183, 0.50, 0.47, 0.0212
    xs = [0.0 + i * (w + gap) for i in range(5)]
    box(ax, xs[0], y, w, h, '공공 공고 수집', ["공공데이터포털 구조동물 API", f"{A['source_rows']:,}건 · 51필드", "2023-01~2025-09 입소", "사진 155,044장(9개 시도)"], FILL['in'], '입력')
    box(ax, xs[1], y, w, h, '정제·품질 감사', [f"일괄 갱신 {A['excluded_bulk']:,}건 제외", f"나이·체중 오류 {A['flags']['age_invalid'] + A['flags']['weight_invalid']:,}건 결측", "사후 기록 항목 입력 제외", f"분석 대상 {A['eligible']:,}건"], FILL['proc'], '처리 1')
    box(ax, xs[2], y, w, h, '타깃·분할', ["종료 상태 → 경쟁 원인 5종", r"$T_0$(2025-01-01) 기준 재검열", f"학습 {S['n']['dev']:,}건", f"시험 {S['n']['test']:,}건(보호소 격리)"], FILL['proc'], '처리 2')
    box(ax, xs[3], y, w, h, '이산시간 경쟁위험 모형', ["12구간 인-기간 전개", r"GBDT → 위험률 $h_{jk}(x)$", r"→ 누적발생함수 $F_k(t\mid x)$", "후보 5종과 동일 조건 비교"], FILL['model'], '처리 3')
    box(ax, xs[4], y, w, h, '의사결정 지원 앱', ["원인별 30·90·180일 확률", "보호 경과일 조건부 갱신", "요인 기여(TreeSHAP)", "우선 지원 목록·CSV"], FILL['out'], '출력')
    for i in range(4): arrow(ax, (xs[i] + w + 0.003, y + h / 2), (xs[i + 1] - 0.003, y + h / 2))
    y2, h2 = 0.03, 0.31
    box(ax, xs[0], y2, 2 * w + gap, h2, '합성 공고 생성기(순차 조건부 GBDT)', ["실제 90,404건으로 적합 → 합성 10만 건 공개", "유사성(C2ST)·수량(학습곡선)·효용(TSTR) 검증"], FILL['syn'])
    box(ax, xs[2], y2, 2 * w + gap, h2, '구현 검증', [f"단위 테스트 {N_TESTS}건: 우도 구성·CIF 대수·분할 격리", "정답을 아는 모의실험: 참 CIF 복원 오차"], FILL['chk'])
    box(ax, xs[4], y2, w, h2, '공개 데모', ["실제 공고 대신", "합성 동물만 표시"], FILL['syn'])
    arrow(ax, (xs[1] + w / 2, y - 0.006), (xs[1] + w / 2, y2 + h2 + 0.006))
    arrow(ax, (xs[3] + w / 2, y2 + h2 + 0.006), (xs[3] + w / 2, y - 0.006))
    arrow(ax, (xs[4] + w / 2, y2 + h2 + 0.006), (xs[4] + w / 2, y - 0.006))
    out = V2 / 'figures'; out.mkdir(exist_ok=True)
    fig.savefig(out / 'fig1_overview.png', dpi=400); fig.savefig(out / 'fig1_overview.pdf')
    print('saved')


if __name__ == '__main__':
    main()
