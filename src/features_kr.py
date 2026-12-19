"""국내 자료용 특징. 접수 시점에 알 수 있는 정보만 쓴다. 인터페이스는 features.Featurizer와 같다.

주의: '특징' 글(special_mark)은 종료 뒤에 고쳐 쓴 흔적이 있다('입양', '반환', '폐사' 같은 단어).
결과를 직접 드러내는 단어는 쓰지 않고 성격·건강·발견 정황을 가리키는 단어만 0/1 특징으로 쓰며,
이 묶음(text)은 누수 가능성이 있어 주 모델에서 빼고 별도 실험에서만 쓴다.
"""
import numpy as np
import pandas as pd

AGE = [("age_1y", 1, 1), ("age_2_3y", 2, 3), ("age_4_7y", 4, 7), ("age_8y_plus", 8, 99)]   # 기준: 0세
WEIGHT = [("w_3_7kg", 3, 7), ("w_7_15kg", 7, 15), ("w_15kg_plus", 15, 999)]                 # 기준: 3kg 미만
COLORS = {"c_white": "흰|백", "c_black": "검", "c_brown": "갈|황|베이지|크림|레몬", "c_gray": "회|고등어",
          "c_tricolor": "삼색|치즈|노랑|줄무늬"}
TEXT = {"t_friendly": "온순|순함|순해|친화|활발|사람을? ?좋아|애교", "t_wary": "사나|공격|입질|경계|예민",
        "t_timid": "겁", "t_owner_sign": "목줄|인식표|칩|옷", "t_injury": "교통사고|골절|부상|외상|절뚝",
        "t_ill": "기력|탈수|설사|피부|진드기", "t_young": "새끼|자견|자묘|수유|임신|젖", "t_feral": "포획|들개|야생"}


class FeaturizerKR:
    default_groups = ["basic", "body", "season", "breed", "color", "region"]   # 주 모델에 쓰는 묶음

    def __init__(self, n_breeds: int = 20):
        self.n_breeds = n_breeds

    def fit(self, df):
        self.breeds = df["breed"].value_counts().index[: self.n_breeds].tolist()
        self.sidos = df["sido"].value_counts().index[1:].tolist()      # 가장 많은 시도가 기준
        self._set_groups()
        return self

    def _set_groups(self):
        self.groups = {
            "basic": ["is_cat", "male", "sex_unknown", "neutered", "neuter_unknown", "under_60d"]
            + [a[0] for a in AGE] + ["cat_x_" + a[0] for a in AGE] + ["cat_x_under_60d"],
            "body": [w[0] for w in WEIGHT] + ["w_missing"],
            "season": ["month_sin", "month_cos"],
            "breed": ["breed_" + b for b in self.breeds],
            "color": list(COLORS),
            "region": ["sido_" + s for s in self.sidos] + ["care_is_clinic"],
            "text": list(TEXT),
        }
        self.names = [n for g in self.groups.values() for n in g]

    def state(self):
        return dict(kind="kr", breeds=self.breeds, sidos=self.sidos)

    @classmethod
    def from_state(cls, s):
        fz = cls()
        fz.breeds, fz.sidos = s["breeds"], s["sidos"]
        fz._set_groups()
        return fz

    def _raw(self, df):
        f = {}
        cat = (df["animal_type"] == "고양이").to_numpy(float)
        f["is_cat"] = cat
        f["male"] = (df["sex"] == "M").to_numpy(float)
        f["sex_unknown"] = (df["sex"] == "Q").to_numpy(float)
        f["neutered"] = (df["neuter"] == "Y").to_numpy(float)
        f["neuter_unknown"] = (df["neuter"] == "U").to_numpy(float)
        f["under_60d"] = df["under_60d"].to_numpy(float)
        f["cat_x_under_60d"] = f["under_60d"] * cat
        age = df["age_years"].fillna(1).to_numpy()
        for name, lo, hi in AGE:
            f[name] = ((age >= lo) & (age <= hi)).astype(float)
            f["cat_x_" + name] = f[name] * cat
        w = df["weight_kg"].to_numpy(float)
        for name, lo, hi in WEIGHT:
            f[name] = ((w >= lo) & (w < hi)).astype(float)
        f["w_missing"] = np.isnan(w).astype(float)
        month = pd.to_datetime(df["intake_time"]).dt.month.to_numpy()
        f["month_sin"], f["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
        for b in self.breeds:
            f["breed_" + b] = (df["breed"] == b).to_numpy(float)
        col = df["color"].fillna("")
        for name, pat in COLORS.items():
            f[name] = col.str.contains(pat).to_numpy(float)
        for s in self.sidos:
            f["sido_" + s] = (df["sido"] == s).to_numpy(float)
        f["care_is_clinic"] = df["care_name"].fillna("").str.contains("병원").to_numpy(float)
        txt = df["special_mark"].fillna("")
        for name, pat in TEXT.items():
            f[name] = txt.str.contains(pat).to_numpy(float)
        return np.column_stack([f[n] for n in self.names])

    def transform(self, df, groups=None):
        groups = groups or self.default_groups
        keep = [i for i, n in enumerate(self.names) if any(n in self.groups[g] for g in groups)]
        return self._raw(df)[:, keep]

    def names_for(self, groups=None):
        groups = groups or self.default_groups
        return [n for n in self.names if any(n in self.groups[g] for g in groups)]
