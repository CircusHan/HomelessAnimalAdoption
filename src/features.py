"""입소 시점에 알 수 있는 정보만으로 특징 행렬을 만든다.

이름 유무, 종료 시 나이처럼 입소 이후에 정해지는 값은 쓰지 않는다(누수 방지).
범주 목록은 학습 데이터에서만 정한다. 특징은 모두 0/1(또는 sin, cos)이라 표준화하지
않는다. 드문 범주를 작은 표준편차로 나누면 값이 폭주해 예측이 불안정해지기 때문이다.
"""
import numpy as np
import pandas as pd

AGE_EDGES = [0, 56, 183, 365, 1096, 2557, np.inf]  # 8주, 6개월, 1년, 3년, 7년
AGE_NAMES = ["age_lt8wk", "age_8wk_6mo", "age_6mo_1y", "age_1_3y", "age_3_7y", "age_7y_plus"]
INTAKE_TYPES = ["Owner Surrender", "Public Assist", "Abandoned"]  # 기준: Stray
CONDITIONS = ["Injured", "Sick", "Nursing", "Neonatal"]  # 기준: Normal, 나머지는 Other

GROUPS = {
    "basic": ["is_cat", "male", "fixed", "sex_unknown", "returning"] + AGE_NAMES[1:]
    + ["cat_x_" + a for a in AGE_NAMES[1:]],
    "intake": ["it_" + t for t in INTAKE_TYPES] + ["cond_" + c for c in CONDITIONS] + ["cond_Other"],
    "season": ["month_sin", "month_cos"],
    # "breed", "color"는 fit에서 채운다.
}


def primary_breed(s: pd.Series) -> pd.Series:
    return s.str.replace(" Mix", "", regex=False).str.split("/").str[0].str.strip()


class Featurizer:
    def __init__(self, n_breeds: int = 20, n_colors: int = 10):
        self.n_breeds, self.n_colors = n_breeds, n_colors

    def fit(self, df: pd.DataFrame) -> "Featurizer":
        self.breeds = primary_breed(df["breed"]).value_counts().index[: self.n_breeds].tolist()
        self.colors = df["color"].str.split("/").str[0].value_counts().index[: self.n_colors].tolist()
        self.groups = dict(GROUPS)
        self.groups["breed"] = ["mixed"] + ["breed_" + b for b in self.breeds]
        self.groups["color"] = ["color_" + c for c in self.colors]
        self.names = [n for g in self.groups.values() for n in g]
        return self

    def state(self):
        return dict(kind="austin", breeds=self.breeds, colors=self.colors)

    @classmethod
    def from_state(cls, s):
        fz = cls()
        fz.breeds, fz.colors = s["breeds"], s["colors"]
        fz.groups = dict(GROUPS, breed=["mixed"] + ["breed_" + b for b in fz.breeds],
                         color=["color_" + c for c in fz.colors])
        fz.names = [n for g in fz.groups.values() for n in g]
        return fz

    def _raw(self, df: pd.DataFrame) -> np.ndarray:
        f = {}
        cat = (df["animal_type"] == "Cat").to_numpy(float)
        sex = df["sex_upon_intake"].fillna("Unknown")
        f["is_cat"] = cat
        f["male"] = sex.str.contains("Male").to_numpy(float)
        f["fixed"] = sex.str.contains("Neutered|Spayed").to_numpy(float)
        f["sex_unknown"] = (sex == "Unknown").to_numpy(float)
        f["returning"] = (df["visit_no"] > 0).to_numpy(float)
        bucket = np.digitize(df["age_days"].fillna(365).to_numpy(), AGE_EDGES[1:-1])
        for k, name in enumerate(AGE_NAMES):
            if k == 0:
                continue  # 기준 범주
            f[name] = (bucket == k).astype(float)
            f["cat_x_" + name] = f[name] * cat
        for t in INTAKE_TYPES:
            f["it_" + t] = (df["intake_type"] == t).to_numpy(float)
        for c in CONDITIONS:
            f["cond_" + c] = (df["intake_condition"] == c).to_numpy(float)
        f["cond_Other"] = (~df["intake_condition"].isin(CONDITIONS + ["Normal"])).to_numpy(float)
        month = pd.to_datetime(df["intake_time"]).dt.month.to_numpy()
        f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
        f["mixed"] = (df["breed"].str.contains(" Mix", regex=False) | df["breed"].str.contains("/", regex=False)).to_numpy(float)
        pb = primary_breed(df["breed"])
        for b in self.breeds:
            f["breed_" + b] = (pb == b).to_numpy(float)
        pc = df["color"].str.split("/").str[0]
        for c in self.colors:
            f["color_" + c] = (pc == c).to_numpy(float)
        return np.column_stack([f[n] for n in self.names])

    def transform(self, df: pd.DataFrame, groups=None) -> np.ndarray:
        X = self._raw(df)
        if groups is None:
            return X
        keep = [i for i, n in enumerate(self.names) if any(n in self.groups[g] for g in groups)]
        return X[:, keep]

    def names_for(self, groups=None):
        if groups is None:
            return list(self.names)
        return [n for n in self.names if any(n in self.groups[g] for g in groups)]
