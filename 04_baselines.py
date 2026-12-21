"""Bước 4: TF-IDF + Naive Bayes và TF-IDF + Logistic Regression.
- Chọn siêu tham số trên tập kiểm định, đánh giá một lần trên tập kiểm tra.
- Chạy với --lang vi (mặc định) và --lang en (đối chiếu bản gốc, Bảng 3.2).
- Với --lang vi còn chạy: hai đường cơ sở đối chứng (độ dài, định dạng), thuật ngữ nổi bật và learning curve."""
import argparse
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
from common import Timer, format_features, length_feature, load_split, metrics, save_part

GRID = {
    "nb": {"ngram": [(1, 1), (1, 2)], "alpha": [0.1, 0.5, 1.0]},
    "lr": {"ngram": [(1, 1), (1, 2)], "C": [0.5, 1.0, 4.0, 10.0]},
}


def build(name, p):
    vec = TfidfVectorizer(ngram_range=p["ngram"], min_df=2, max_features=100_000, sublinear_tf=True)
    if name == "nb":
        clf = MultinomialNB(alpha=p["alpha"])
    else:
        clf = LogisticRegression(C=p["C"], solver="liblinear", max_iter=2000)  # mặc định L2
    return make_pipeline(vec, clf)


def tune(name, tr, va, col):
    keys = list(GRID[name])
    best, best_f1 = None, -1
    for vals in itertools.product(*GRID[name].values()):
        p = dict(zip(keys, vals))
        m = build(name, p).fit(tr[col], tr.label)
        f1 = f1_score(va.label, m.predict(va[col]))
        print(f"  {name} {p} -> F1 kiểm định {f1:.4f}")
        if f1 > best_f1:
            best, best_f1 = p, f1
    return best


def top_terms(nb, lr, k=15):
    rows = []
    vec, clf = lr.named_steps["tfidfvectorizer"], lr.named_steps["logisticregression"]
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    for lab, idx in (("phishing", np.argsort(-coef)[:k]), ("hợp lệ", np.argsort(coef)[:k])):
        rows += [{"model": "LR", "lop": lab, "rank": r + 1, "term": names[i], "score": coef[i]} for r, i in enumerate(idx)]
    vec, clf = nb.named_steps["tfidfvectorizer"], nb.named_steps["multinomialnb"]
    names = vec.get_feature_names_out()
    ratio = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    for lab, idx in (("phishing", np.argsort(-ratio)[:k]), ("hợp lệ", np.argsort(ratio)[:k])):
        rows += [{"model": "NB", "lop": lab, "rank": r + 1, "term": names[i], "score": ratio[i]} for r, i in enumerate(idx)]
    pd.DataFrame(rows).to_csv(C.OUT / "top_terms.csv", index=False, encoding="utf-8-sig")
    print(f"[ghi] {C.OUT / 'top_terms.csv'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["vi", "en"], default="vi")
    args = ap.parse_args()
    col = "text_vi" if args.lang == "vi" else "text_en"
    d = load_split(col)
    tr, va, te = d["train"], d["val"], d["test"]
    print(f"train {len(tr)}, val {len(va)}, test {len(te)}")

    res, fitted, params = {}, {}, {}
    for name in ("nb", "lr"):
        p = tune(name, tr, va, col)
        with Timer() as t_fit:
            m = build(name, p).fit(tr[col], tr.label)
        with Timer() as t_inf:
            prob = m.predict_proba(te[col])[:, 1]
        met = metrics(te.label, prob)
        fitted[name], params[name] = m, p
        pd.DataFrame({"id": te.id, "y": te.label, "prob": prob}).to_csv(C.PRED / f"{args.lang}_{name}.csv", index=False)
        print(f"{name.upper()} ({args.lang}) tốt nhất {p}: " + ", ".join(f"{k}={v:.4f}" for k, v in met.items() if v is not None))
        if args.lang == "vi":
            for k, v in met.items():
                res[f"{name}.{k}_mean"] = v
                res[f"{name}.{k}_std"] = 0.0  # NB/LR tất định: không có biến thiên theo seed
            res[f"{name}.train_min"] = t_fit.sec / 60
            res[f"{name}.infer_ms"] = t_inf.sec / len(te) * 1000
            res[f"{name}.params"] = json.dumps({k: list(v) if isinstance(v, tuple) else v for k, v in p.items()})
            joblib.dump(m, C.MODELS / f"{name}_vi.joblib")
        else:
            res[f"en.{name}.f1_mean"] = met["f1"]

    if args.lang == "vi":
        top_terms(fitted["nb"], fitted["lr"])
        # đường cơ sở đối chứng: chỉ độ dài / chỉ định dạng
        for tag, fn in (("len_only", length_feature), ("format_only", format_features)):
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(fn(tr[col]), tr.label)
            prob = m.predict_proba(fn(te[col]))[:, 1]
            res[f"baseline.{tag}.f1"] = metrics(te.label, prob)["f1"]
            print(f"Đường cơ sở {tag}: F1 = {res[f'baseline.{tag}.f1']:.4f}")
        # learning curve (Hình 3.7): huấn luyện trên một phần tập train, đánh giá trên test
        lc = []
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            sub = tr.groupby("label", group_keys=False).sample(frac=frac, random_state=0) if frac < 1 else tr
            for name in ("nb", "lr"):
                m = build(name, params[name]).fit(sub[col], sub.label)
                lc.append({"model": name.upper(), "frac": frac, "n": len(sub),
                           "f1": f1_score(te.label, m.predict(te[col]))})
        pd.DataFrame(lc).to_csv(C.OUT / "learning_curve_sklearn.csv", index=False)

    save_part("baselines_" + args.lang, res)


if __name__ == "__main__":
    main()
