"""Bước 7: phần mở rộng URL trên PhishVN (đặc trưng lexical, bỏ is_https theo khuyến nghị của tác giả bộ dữ liệu).
Tên cột của PhishVN được tự dò; nếu dò sai hãy chỉ định: --label_col, --scenario_col, --key.
Chạy 00_inspect_data.py trước để xem cột."""
import argparse
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from common import metrics, read_csv_any, save_part

LABEL_CANDS = ["label", "is_phishing", "phishing", "class", "target", "y"]
SCEN_CANDS = ["scenario", "impersonation_scenario", "scenario_label", "abuse_type", "brand_category", "category"]
KEY_CANDS = ["id", "url_id", "record_id", "uid", "url"]
POS_STR = {"1", "phishing", "phish", "malicious", "bad", "true"}


def first(cols, cands):
    low = {c.lower(): c for c in cols}
    return next((low[c] for c in cands if c in low), None)


def find(name):
    hits = list(C.PHISHVN_DIR.rglob(name))
    return hits[0] if hits else None


def to_label(s):
    num = pd.to_numeric(s, errors="coerce")
    if num.notna().all():
        return (num > 0).astype(int)
    return s.astype(str).str.strip().str.lower().isin(POS_STR).astype(int)


def enrich(df, extra, key):
    """Ghép thêm cột từ bảng khác theo khóa chung (chỉ lấy cột chưa có)."""
    if extra is None or key is None or key not in extra.columns or key not in df.columns:
        return df
    add = [c for c in extra.columns if c not in df.columns]
    return df.merge(extra[[key] + add].drop_duplicates(key), on=key, how="left") if add else df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label_col")
    ap.add_argument("--scenario_col")
    ap.add_argument("--key")
    args = ap.parse_args()

    feats_tab = read_csv_any(find("vn_compphish.csv")) if find("vn_compphish.csv") else None
    meta_tab = read_csv_any(find("dataset_url.csv")) if find("dataset_url.csv") else None
    split_files = {s: find(f"url_{s}.csv") for s in ("train", "val", "test")}

    if all(split_files.values()):
        parts = {s: read_csv_any(p) for s, p in split_files.items()}
        print("Dùng phân chia chính thức của PhishVN")
    else:
        base = feats_tab if feats_tab is not None else meta_tab
        if base is None:
            raise SystemExit(f"Không thấy file PhishVN trong {C.PHISHVN_DIR}")
        lab = args.label_col or first(base.columns, LABEL_CANDS)
        tr, rest = train_test_split(base, test_size=0.3, stratify=base[lab], random_state=C.SPLIT_SEED)
        va, te = train_test_split(rest, test_size=0.5, stratify=rest[lab], random_state=C.SPLIT_SEED)
        parts = {"train": tr, "val": va, "test": te}
        print("Không thấy phân chia chính thức: tự chia 70/15/15")

    for s in parts:
        key = args.key or first(parts[s].columns, KEY_CANDS)
        parts[s] = enrich(enrich(parts[s], feats_tab, key), meta_tab, key)
    cols = parts["train"].columns
    lab = args.label_col or first(cols, LABEL_CANDS)
    scen = args.scenario_col or first(cols, SCEN_CANDS)
    if lab is None:
        raise SystemExit(f"Không dò được cột nhãn trong {list(cols)}; dùng --label_col")
    skip = {lab.lower(), "is_https"} | set(KEY_CANDS) | {c.lower() for c in SCEN_CANDS}
    feat = [c for c in cols if c.lower() not in skip and pd.api.types.is_numeric_dtype(parts["train"][c])
            and not re.search(r"tier|confidence|split|fold|time|date", c, re.I)]
    print(f"Nhãn: {lab}; kịch bản: {scen}; {len(feat)} đặc trưng: {feat}")
    if len(feat) < 5:
        raise SystemExit("Quá ít đặc trưng số: kiểm tra lại file vn_compphish.csv và tham số --key")

    X = {s: parts[s][feat].fillna(0).values for s in parts}
    y = {s: to_label(parts[s][lab]).values for s in parts}
    print({s: np.bincount(y[s], minlength=2).tolist() for s in y})

    cands = {
        "lr": [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)) for c in (0.1, 1.0, 10.0)],
        "rf": [RandomForestClassifier(n_estimators=300, max_depth=md, n_jobs=-1, random_state=C.SPLIT_SEED)
               for md in (None, 20)],
    }
    res = {"url.n_features": len(feat)}
    for name, models in cands.items():
        best = max(models, key=lambda m: f1_score(y["val"], m.fit(X["train"], y["train"]).predict(X["val"])))
        best.fit(X["train"], y["train"])
        prob = best.predict_proba(X["test"])[:, 1]
        met = metrics(y["test"], prob)
        print(f"URL {name.upper()}: " + ", ".join(f"{k}={v:.4f}" for k, v in met.items() if v is not None))
        res.update({f"url.{name}.{k}": v for k, v in met.items()})
        if scen and name == "rf":
            te = parts["test"].assign(_y=y["test"], _p=(prob >= 0.5).astype(int))
            ph = te[te._y == 1].copy()
            ph["_s"] = ph[scen].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True)
            for s, g in ph.groupby("_s"):
                res[f"url.scenario.{s}.recall"] = recall_score(g._y, g._p, zero_division=0)
                res[f"url.scenario.{s}.n"] = int(len(g))
            print("Tỷ lệ phát hiện (recall) theo kịch bản của RF:",
                  {k.split('.')[2]: round(v, 4) for k, v in res.items() if k.endswith(".recall")})
    save_part("url", res)


if __name__ == "__main__":
    main()
