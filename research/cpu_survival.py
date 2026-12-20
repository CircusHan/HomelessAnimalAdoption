"""CPU-sized tabular neural competing-risk model with exact partial exposure.

Six positive cause-specific rates are constant within each prespecified interval.
The likelihood uses actual exposure (including fractional days), not rounded
survival labels. These rates imply coherent six-cause CIFs and survival.
This does not fix the retrospective source's update-time outcome proxies.
"""
import copy
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

EDGES = np.array([0., 1., 3., 7., 14., 30., 60., 90., 120., 180.])
CAUSES = ['입양', '자연사', '안락사', '반환', '기증', '방사']


class TabularFeatures:
    """Explicit allowlist; no IDs, outcome, duration, edited narrative or photos.

    Median imputation, scaling, and category dictionaries fit on training only.
    Shelter identity is reserved for splitting; only a clinic-name flag is used.
    Retrospective structured attributes are not certified intake-time attributes.
    """
    categorical = {'animal_type': 8, 'breed': 64, 'color': 32,
                   'sex': 8, 'neuter': 8, 'sido': 24}

    @staticmethod
    def numeric(df):
        age = pd.to_numeric(df.age_years, errors='coerce').to_numpy(dtype=float, copy=True)
        weight = pd.to_numeric(df.weight_kg, errors='coerce').to_numpy(dtype=float, copy=True)
        age[(age < 0) | (age > 40)] = np.nan
        weight[(weight < .05) | (weight > 80)] = np.nan
        month = pd.to_datetime(df.intake_time).dt.month.to_numpy()
        return np.column_stack([age, np.log1p(weight),
            pd.to_numeric(df.under_60d, errors='coerce').to_numpy(float),
            np.sin(2*np.pi*month/12), np.cos(2*np.pi*month/12),
            df.care_name.fillna('').str.contains('병원').to_numpy(float)])

    def fit(self, df):
        x = self.numeric(df)
        self.median = np.nanmedian(x, axis=0)
        self.median = np.nan_to_num(self.median)
        filled = np.where(np.isnan(x), self.median, x)
        self.mean = filled.mean(0)
        self.scale = filled.std(0)
        self.scale[self.scale < 1e-6] = 1
        base = ['age_years', 'log1p_weight_kg', 'under_60d',
                'month_sin', 'month_cos', 'care_is_clinic']
        self.names = base + [n+'_missing' for n in base]
        self.categories = {}
        for col, limit in self.categorical.items():
            values = df[col].fillna('').astype(str)
            counts = values[values != ''].value_counts()
            self.categories[col] = counts.head(limit).index.tolist()
            self.names += [col+'='+v for v in self.categories[col]]
            self.names += [col+'=<missing>', col+'=<other>']
        return self

    def transform(self, df):
        x = self.numeric(df)
        missing = np.isnan(x)
        chunks = [(np.where(missing, self.median, x)-self.mean)/self.scale,
                  missing.astype(float)]
        for col, values in self.categories.items():
            raw = df[col].fillna('').astype(str)
            chunks += [np.column_stack([raw.eq(v).to_numpy(float) for v in values]
                + [raw.eq('').to_numpy(float), (~raw.isin(values+[''])).to_numpy(float)])]
        result = np.column_stack(chunks).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite features')
        return result

    def state(self):
        return dict(median=self.median.tolist(), mean=self.mean.tolist(),
                    scale=self.scale.tolist(), categories=self.categories, names=self.names)

    @classmethod
    def from_state(cls, state):
        obj = cls()
        for key in ['median', 'mean', 'scale']:
            setattr(obj, key, np.asarray(state[key]))
        obj.categories, obj.names = state['categories'], state['names']
        return obj


def exposure_targets(t, event, edges=EDGES):
    t, event, edges = np.asarray(t, float), np.asarray(event), np.asarray(edges, float)
    if (t.ndim != 1 or t.shape != event.shape or not np.isfinite(t).all()
            or np.any(t <= 0) or np.any(event != event.astype(int))
            or not np.isin(event, range(7)).all()):
        raise ValueError('Expected positive durations and cause codes 0..6')
    if edges[0] != 0 or np.any(np.diff(edges) <= 0):
        raise ValueError('Edges must start at zero and increase')
    clipped = np.minimum(t, edges[-1])
    exposure = np.clip(clipped[:, None]-edges[:-1], 0, np.diff(edges))
    cause = np.where(t <= edges[-1], event, 0).astype(np.int64)
    # A boundary event belongs to the interval ending at that boundary.
    interval = np.searchsorted(edges[1:], clipped, side='left')
    return (torch.tensor(exposure, dtype=torch.float32),
            torch.tensor(interval, dtype=torch.long), torch.tensor(cause, dtype=torch.long))


def rate_nll(rates, exposure, interval, cause, reduction='mean'):
    """Continuous-time likelihood, all causes contribute to total hazard."""
    nll = (rates.sum(-1)*exposure).sum(-1)
    has_event = cause > 0
    log_rate = torch.log(rates[torch.arange(len(rates)), interval, (cause-1).clamp(min=0)])
    nll = nll-torch.where(has_event, log_rate, 0.)
    return nll.mean() if reduction == 'mean' else nll


def rates_to_probabilities(rates, horizons, edges=EDGES):
    rates = np.asarray(rates, dtype=np.float64)
    if (rates.ndim != 3 or rates.shape[1:] != (len(edges)-1, 6)
            or not np.isfinite(rates).all() or np.any(rates <= 0)):
        raise ValueError('Expected finite positive [animal, interval, six causes] rates')
    if any(h < 0 or h > edges[-1] for h in horizons):
        raise ValueError('Prediction horizon outside fitted time range')
    result = []
    for h in horizons:
        surv, cif = np.ones(len(rates)), np.zeros((len(rates), 6))
        for j, width in enumerate(np.clip(h-edges[:-1], 0, np.diff(edges))):
            total = rates[:, j].sum(-1)
            mass = surv*(-np.expm1(-total*width))
            cif += mass[:, None]*rates[:, j]/total[:, None]
            surv *= np.exp(-total*width)
        result.append(np.column_stack([surv, cif]))
    return np.stack(result, axis=1)


class PiecewiseRiskNet(nn.Module):
    def __init__(self, n_features, width=64, dropout=.1):
        super().__init__()
        self.config = dict(n_features=n_features, width=width, dropout=dropout)
        self.hidden = nn.Sequential(nn.Linear(n_features, width), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(width, width), nn.SiLU(), nn.Dropout(dropout))
        self.head = nn.Linear(width, (len(EDGES)-1)*6)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, -6.)

    def forward(self, x):
        return torch.nn.functional.softplus(self.head(self.hidden(x)).reshape(-1, len(EDGES)-1, 6))+1e-8


def predict_rates(model, x, batch_size=2048):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x[i:i+batch_size])).numpy()
                               for i in range(0, len(x), batch_size)])


def train_net(x, t, event, *, width=64, seed=0, epochs=30, batch_size=1024,
              validation=None, patience=5):
    torch.manual_seed(seed)
    model = PiecewiseRiskNet(x.shape[1], width=width)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.001)
    features, targets = torch.from_numpy(x), exposure_targets(t, event)
    if validation is not None:
        vx, vt, ve = validation
        vtargets = exposure_targets(vt, ve)
    history, best, best_state, best_epoch, stale = [], float('inf'), None, 0, 0
    start = time.monotonic()
    for epoch in range(1, epochs+1):
        model.train()
        order, total = torch.randperm(len(x)), 0.
        for ix in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = rate_nll(model(features[ix]), *(a[ix] for a in targets))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            total += loss.item()*len(ix)
        row = dict(epoch=epoch, train_nll=total/len(x), elapsed_seconds=time.monotonic()-start)
        if validation is not None:
            vrates = torch.from_numpy(predict_rates(model, vx))
            with torch.no_grad():
                value = rate_nll(vrates, *vtargets).item()
            row['validation_nll'] = value
            if value < best-1e-4:
                best, best_state, best_epoch, stale = value, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                stale += 1
        history.append(row)
        if epoch == 1 or epoch % 5 == 0:
            print(dict(stage='neural_epoch', width=width, seed=seed, **row), flush=True)
        if validation is not None and stale >= patience:
            break
    if validation is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = epochs
    model.eval()
    return model, history, best_epoch


def calibrate_rates(rates, t, event):
    """Six bounded multiplicative offsets, fitted only on calibration outcomes.

    Rates, rather than separate horizon probabilities, are calibrated to retain
    coherent CIFs. Fixed shrinkage stabilizes infrequent outcomes. No test tuning.
    """
    r = torch.tensor(rates, dtype=torch.float64)
    targets = exposure_targets(t, event)
    parameter = torch.zeros(6, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([parameter], max_iter=60, line_search_fn='strong_wolfe')
    def closure():
        optimizer.zero_grad()
        offset = 2*torch.tanh(parameter)
        loss = rate_nll(r*offset.exp(), *targets)+.01*offset.square().mean()
        loss.backward()
        return loss
    before = rate_nll(r, *targets).item()
    optimizer.step(closure)
    offset = (2*torch.tanh(parameter)).detach().numpy()
    after = rate_nll(r*torch.from_numpy(np.exp(offset)), *targets).item()
    return np.exp(offset), dict(before_nll=before, after_nll=after, log_offsets=offset.tolist())
