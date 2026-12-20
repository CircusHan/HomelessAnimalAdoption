"""Figure 3 — evaluation summary (3 panels) drawn directly from results/*.json and test predictions."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
sys.path.insert(0, str(Path(__file__).resolve().parent))
from survival import EDGES, K
from train_eval import load, V2

for f in ['malgun.ttf', 'malgunbd.ttf']:
    fm.fontManager.addfont(f'/Applications/Microsoft Word.app/Contents/Resources/DFonts/{f}')
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'font.size': 6.5, 'axes.linewidth': 0.6,
                     'axes.spines.top': False, 'axes.spines.right': False, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
                     'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'legend.frameon': False, 'legend.fontsize': 6,
                     'axes.titlesize': 7.2, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
C = {'입양': '#2e9d6a', '반환': '#3b7dd8', '자연사': '#7b8794', '안락사': '#d9534f', '기증·방사': '#9b6bd3'}
INK, BLUE, ORANGE, GRAY = '#1f2933', '#2563a8', '#d97a1c', '#9aa5b1'


def main():
    M = json.loads((V2 / 'results/metrics_main.json').read_text())
    S = json.loads((V2 / 'results/exp_structure.json').read_text())
    Y = json.loads((V2 / 'results/synthetic.json').read_text())
    d = load(); te = d[d.split.str.startswith('test')].reset_index(drop=True)
    full = np.load(V2 / 'artifacts/pred/DT-GBM_full.npy').astype(float)
    fig, ax3 = plt.subplots(1, 3, figsize=(6.0, 1.72), gridspec_kw={'wspace': 0.42, 'left': 0.065, 'right': 0.99, 'bottom': 0.2, 'top': 0.885}); ax = [ax3[0], None, ax3[1], ax3[2]]
    # A: predicted mean CIF (lines) vs observed cumulative incidence (markers), all causes, seen agencies
    a = ax[0]; m = (te.split == 'test_seen').values
    for k, name in enumerate(C):
        obs = [((te.days[m] <= e) & (te.cause[m] == k + 1)).mean() for e in EDGES]
        a.plot(EDGES, full[m][:, :, k].mean(0), color=C[name], lw=1.1)
        a.plot(EDGES, obs, 'o', color=C[name], ms=2.2, mfc='white', mew=0.7)
        end = full[m][:, -1, k].mean(); a.text(186, end + {'자연사': 0.012, '입양': -0.012}.get(name, 0), name, color=C[name], fontsize=5.6, va='center')
    a.set_xlim(0, 250); a.set_xticks([0, 30, 90, 180]); a.set_ylim(0, 0.32); a.spines['bottom'].set_bounds(0, 180); a.set_xlabel('입소 후 경과일'); a.set_ylabel('누적발생확률')
    a.set_title('A  원인별 CIF: 예측(선)·관측(○)')
    # C: training structure vs length of history
    c = ax[2]; W = sorted(S, key=int)
    for key, col, lab, mk in [('hazard', BLUE, '위험률(검열 반영)', 'o'), ('naive', GRAY, '이진(미종료=음성)', '^'), ('complete', ORANGE, '이진(완전관측만)', 's')]:
        v = np.array([S[w]['180'][key]['brier'] for w in W]); ok = v < 0.21
        c.plot(np.arange(len(W))[ok], v[ok], '-' + mk, color=col, ms=2.8, lw=0.9, label=lab)
    c.text(2.12, 0.1995, '≤3개월: 학습 불가', fontsize=5.6, color=ORANGE, va='center')
    c.set_ylim(0.166, 0.232)
    c.set_xticks(range(len(W))); c.set_xticklabels(W); c.set_xlabel('학습 이력 길이(개월)'); c.set_ylabel('180일 Brier (↓)'); c.legend(loc='upper right', handlelength=1.4, borderaxespad=0)
    c.set_title('B  학습 구조 × 이력 길이')
    # D: synthetic quantity — train on synthetic / real, test on real
    e = ax[3]; U = Y['utility']
    for key, col, lab, mk in [('real', INK, '실제 행으로 학습', 'o'), ('synthetic', '#8e5bc4', '합성 행으로 학습', 's')]:
        ns = sorted(U[key], key=int); mean = [np.mean([r['90']['brier'] for r in U[key][n]]) for n in ns]
        e.plot([int(n) for n in ns], mean, '-' + mk, color=col, ms=2.6, lw=0.9, label=lab)
    e.axvline(Y['n_generator_train'], color=GRAY, lw=0.6, ls=':'); e.text(Y['n_generator_train'] * 0.88, 0.1742, '생성기\n학습 규모', fontsize=5.6, color=GRAY, ha='right', va='center')
    e.set_xscale('log'); e.set_xlabel('학습 행 수'); e.set_ylabel('90일 Brier (↓)'); e.legend(loc='upper right', handlelength=1.4, borderaxespad=0)
    e.set_title('C  학습 행 수와 실제 시험 성능')
    fig.savefig(V2 / 'figures/fig3_results.png', dpi=400); fig.savefig(V2 / 'figures/fig3_results.pdf'); print('saved')


if __name__ == '__main__':
    main()
