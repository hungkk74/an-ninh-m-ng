"""Bước 7: phần mở rộng URL trên PhishVN v3.1.1.
- Đặc trưng: 21 đặc trưng lexical trong vn_compphish.csv (bỏ is_https theo docs/schema.md).
- Phân chia: cột split chính thức (theo tên miền đăng ký và thời gian).
- Loại URL trùng theo url_duplicates.csv (bỏ các dòng drop_id).
- Kịch bản (scenario) lấy từ dataset_url.csv; được gắn cho cả URL phishing và hợp lệ nên tính được F1 theo kịch bản."""
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from common import metrics, read_csv_any, save_part
from url_features import FEATURES
# tên kịch bản trong PhishVN -> tên khóa dùng trong báo cáo
SCEN_NAME = {"gov": "government"}


def find(name):
    hits = list(C.PHISHVN_DIR.rglob(name))
    if not hits:
        raise SystemExit(f"Không thấy {name} trong {C.PHISHVN_DIR}")
    return hits[0]


def load():
    feats = read_csv_any(find("vn_compphish.csv"))
    meta = read_csv_any(find("dataset_url.csv"))[["id", "url_norm", "scenario"]]
    df = feats.merge(meta, left_on="url", right_on="url_norm", how="left")
    n0 = len(df)
    dup_path = list(C.PHISHVN_DIR.rglob("url_duplicates.csv"))
    if dup_path:
        drop = set(read_csv_any(dup_path[0]).drop_id)
        df = df[~df.id.isin(drop)]
    print(f"PhishVN: {n0} URL, còn {len(df)} sau khi bỏ URL trùng")
    df["label"] = pd.to_numeric(df.label).astype(int)
    df["scenario"] = df.scenario.fillna("other").astype(str)
    return df


def main():
    df = load()
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise SystemExit(f"Thiếu cột đặc trưng {missing}")
    parts = {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}
    X = {s: parts[s][FEATURES].fillna(0).values for s in parts}
    y = {s: parts[s].label.values for s in parts}
    print({s: f"{len(y[s])} URL ({int(y[s].sum())} phishing)" for s in y})

    cands = {
        "lr": [make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000)) for c in (0.1, 1.0, 10.0)],
        "rf": [RandomForestClassifier(n_estimators=300, max_depth=md, n_jobs=-1, random_state=C.SPLIT_SEED)
               for md in (None, 20)],
    }
    res = {"url.n_features": len(FEATURES), "url.n_train": len(y["train"]), "url.n_val": len(y["val"]),
           "url.n_test": len(y["test"])}
    rows = []
    for name, models in cands.items():
        best = max(models, key=lambda m: f1_score(y["val"], m.fit(X["train"], y["train"]).predict(X["val"])))
        best.fit(X["train"], y["train"])
        prob = best.predict_proba(X["test"])[:, 1]
        met = metrics(y["test"], prob)
        print(f"URL {name.upper()}: " + ", ".join(f"{k}={v:.4f}" for k, v in met.items() if v is not None))
        res.update({f"url.{name}.{k}": v for k, v in met.items()})
        joblib.dump(best, C.MODELS / f"url_{name}.joblib")  # dùng cho demo.py
        if name == "rf":
            te = parts["test"].assign(_p=(prob >= 0.5).astype(int))
            for s, g in te.groupby("scenario"):
                key = SCEN_NAME.get(s, s)
                n_pos = int(g.label.sum())
                f1 = f1_score(g.label, g._p, zero_division=0) if n_pos else None
                rec = recall_score(g.label, g._p, zero_division=0) if n_pos else None
                res[f"url.scenario.{key}.f1"] = f1
                res[f"url.scenario.{key}.recall"] = rec
                res[f"url.scenario.{key}.n"] = len(g)
                res[f"url.scenario.{key}.n_phishing"] = n_pos
                rows.append({"kich_ban": key, "n": len(g), "n_phishing": n_pos, "f1": f1, "recall": rec})
    sc = pd.DataFrame(rows).sort_values("n", ascending=False)
    sc.to_csv(C.OUT / "url_scenarios.csv", index=False, encoding="utf-8-sig")
    print("\nRF theo kịch bản trên tập kiểm tra (kịch bản ít mẫu thì kết quả kém tin cậy):")
    print(sc.to_string(index=False))
    save_part("url", res)


if __name__ == "__main__":
    main()
