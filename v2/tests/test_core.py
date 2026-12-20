"""Unit tests for the likelihood construction, CIF algebra, labelling and splits."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from survival import EDGES, J, K, expand, cif_from_hazard, aalen_johansen, aalen_johansen_daily, interval_of
import models

ART = Path(__file__).resolve().parents[1] / 'artifacts/episodes.parquet'


def test_interval_edges():
    assert interval_of([0, 1, 3, 4, 10, 11, 30, 31, 180, 181]).tolist() == [0, 1, 1, 2, 3, 4, 6, 7, 11, 12]


def test_expand_event_and_censoring():
    # adopted on day 12 with long follow-up: intervals 0..4, label on the last row only
    idx, itv, lab = expand([12], [1], [180])
    assert itv.tolist() == [0, 1, 2, 3, 4] and lab.tolist() == [0, 0, 0, 0, 1]
    # still in care, status known through day 20: only intervals ending by day 14 are complete
    idx, itv, lab = expand([999], [0], [20])
    assert itv.tolist() == [0, 1, 2, 3, 4] and lab.sum() == 0
    # event on day 18 but follow-up ends on day 20 (< edge 21): partial interval -> censored at day 14
    idx, itv, lab = expand([18], [3], [20])
    assert itv.tolist() == [0, 1, 2, 3, 4] and lab.sum() == 0
    # event on day 21 and follow-up 21: interval (14, 21] is complete -> event kept
    idx, itv, lab = expand([21], [3], [21])
    assert lab.tolist() == [0, 0, 0, 0, 0, 3]
    # beyond the 180-day horizon -> J survival rows
    idx, itv, lab = expand([400], [1], [180])
    assert len(itv) == J and lab.sum() == 0


def test_cif_is_a_probability_decomposition():
    rng = np.random.default_rng(0)
    h = rng.dirichlet(np.ones(K + 1) * 0.5, size=(50, J))
    cif, surv = cif_from_hazard(h)
    assert np.allclose(cif[:, -1].sum(1) + surv[:, -1], 1)
    assert (np.diff(cif, axis=1) >= -1e-12).all() and (np.diff(surv, axis=1) <= 1e-12).all()


def test_grouped_aj_equals_empirical_and_daily_aj_without_censoring():
    rng = np.random.default_rng(1)
    days, cause = rng.integers(0, 300, 5000), rng.integers(1, K + 1, 5000)
    follow = np.full(5000, 180)
    cif = cif_from_hazard(aalen_johansen(days, np.where(days <= 180, cause, 0), follow)[None])[0][0]
    daily = aalen_johansen_daily(days, cause, follow)
    for j, e in enumerate(EDGES):
        emp = [((days <= e) & (cause == k)).mean() for k in range(1, K + 1)]
        assert np.allclose(cif[j], emp) and np.allclose(daily[e], emp)


def test_partial_interval_rule_is_unbiased_under_censoring():
    rng = np.random.default_rng(2)
    n = 200_000
    days = rng.geometric(0.03, n); cause = rng.choice([1, 2], n, p=[0.6, 0.4])
    follow = rng.integers(0, 181, n)                                  # independent administrative censoring
    cif = cif_from_hazard(aalen_johansen(days, cause, follow)[None])[0][0]
    for j, e in enumerate(EDGES):
        assert abs(cif[j, 0] - 0.6 * (1 - 0.97 ** e)) < 0.01          # true CIF of cause 1


def test_constant_hazard_model_reproduces_aj():
    """A multinomial-logit hazard model with interval dummies only is the Aalen-Johansen estimator."""
    rng = np.random.default_rng(3)
    n = 20000
    df = pd.DataFrame({c: 'a' for c in models.CAT} | {c: 0.0 for c in models.NUM}, index=range(n))
    y = (rng.geometric(0.04, n) - 1, rng.integers(1, K + 1, n), np.minimum(rng.integers(0, 361, n), 180))
    m = models.DTLogit(C=1e8, tol=1e-10, max_iter=5000).fit(df, y)
    assert np.abs(m.hazard(df.iloc[:1])[0] - aalen_johansen(*y)).max() < 2e-3


def test_encoder_maps_unseen_category_to_missing():
    tr = pd.DataFrame({'c': ['a', 'b', 'a'], 'x': [1.0, 2.0, 3.0]})
    enc = models.Encoder(['c'], ['x']).fit(tr)
    assert enc.transform(pd.DataFrame({'c': ['zzz'], 'x': [np.nan]}))[0, 0] == -1


@pytest.mark.skipif(not ART.exists(), reason='private episode table not available')
class TestData:
    d = pd.read_parquet(ART) if ART.exists() else None

    def test_one_row_per_notice_and_split_partition(self):
        assert self.d.animal_id.is_unique
        assert set(self.d.split) == {'train', 'valid', 'test_seen', 'test_unseen', 'unused', 'excluded'}

    def test_time_order(self):
        d = self.d
        assert d[d.split == 'train'].intake.max() < d[d.split == 'valid'].intake.min()
        assert d[d.split == 'valid'].intake.max() < d[d.split.str.startswith('test')].intake.min()

    def test_agency_isolation(self):
        d = self.d
        dev = set(d[d.split.isin(['train', 'valid'])].agency)
        assert not dev & set(d[d.split == 'test_unseen'].agency)
        assert set(d[d.split == 'test_seen'].agency) <= dev
        assert not d[d.split.isin(['train', 'valid'])].holdout_agency.any()

    def test_asof_labels_use_no_information_after_cutoff(self):
        d = self.d[self.d.split.isin(['train', 'valid'])]
        days, cause, follow = models.labels_asof(d, '2025-01-01')
        event_day = d.intake + pd.to_timedelta(days, 'D')
        assert (event_day[cause > 0] < pd.Timestamp('2025-01-01')).all()
        assert (d.intake + pd.to_timedelta(follow, 'D') < pd.Timestamp('2025-01-01')).all()

    def test_test_set_has_complete_follow_up(self):
        t = self.d[self.d.split.str.startswith('test')]
        assert (t.follow >= 180).all()

    def test_excluded_rows_are_exactly_the_bulk_update(self):
        assert (self.d.split == 'excluded').sum() == self.d.bulk_update.sum() == 35552
