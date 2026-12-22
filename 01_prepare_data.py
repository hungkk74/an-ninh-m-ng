"""Bước 1: gộp nguồn email, làm sạch, loại trùng, cân bằng lớp và chia tập theo nhóm gần trùng.
Kết quả: data/processed/emails_final.csv (cột id, source, label, group, split, text_en)."""
import json
from html import unescape

import numpy as np
import pandas as pd

import config as C
from common import TAG_RE, URL_RE, clean_text, find_col, norm_for_dedupe, normalize_style, read_csv_any, save_part

SUBJ = ["subject", "Subject"]
BODY = ["body", "text", "text_combined", "email text", "Email Text", "message", "content"]
LABEL = ["label", "Label", "class", "is_phishing", "target"]


def locate(name):
    hits = [p for p in C.KAGGLE_DIR.rglob("*.csv") if p.name.lower() == name.lower()]
    if not hits:
        raise SystemExit(f"Không thấy {name} trong {C.KAGGLE_DIR}. Chạy 00_inspect_data.py để xem tên file.")
    return hits[0]


def load_source(name, want_label):
    df = read_csv_any(locate(name))
    body = find_col(df, BODY)
    subj = find_col(df, SUBJ, required=False)
    lab = find_col(df, LABEL)
    df = df[pd.to_numeric(df[lab], errors="coerce") == want_label]
    subj_s = df[subj].fillna("").astype(str) if subj else ""
    text = (subj_s + "\n" + df[body].fillna("").astype(str)) if subj else df[body].fillna("").astype(str)
    out = pd.DataFrame({"source": name.rsplit(".", 1)[0], "label": want_label, "raw": text.values})
    print(f"{name}: {len(out)} email nhãn {want_label}")
    return out


def cut(s, n):
    if len(s) <= n:
        return s
    s = s[:n]
    return s[: s.rfind(" ")] if " " in s else s


def group_split(df, rng):
    """Chia 70/15/15 theo từng lớp; các email chung khóa nhóm gần trùng luôn nằm cùng một tập."""
    df["split"] = ""
    for lab in (0, 1):
        sub = df[df.label == lab]
        groups = rng.permutation(np.asarray(sub.group.unique(), dtype=object))
        sizes = sub.groupby("group").size().reindex(groups).values
        frac = np.cumsum(sizes) / sizes.sum()
        names = np.where(frac <= C.SPLIT[0], "train", np.where(frac <= C.SPLIT[0] + C.SPLIT[1], "val", "test"))
        df.loc[sub.index, "split"] = sub.group.map(dict(zip(groups, names)))
    return df


def main():
    parts = [load_source(n, 1) for n in C.PHISH_SOURCES] + [load_source(n, 0) for n in C.LEGIT_SOURCES]
    df = pd.concat(parts, ignore_index=True)
    n_raw = len(df)
    df["text_en"] = [cut(normalize_style(clean_text(t)), C.MAX_CHARS) for t in df.raw]
    # giữ danh sách URL gốc theo thứ tự để thí nghiệm "Giữ URL" có thể chèn lại vào chỗ URLTOKEN
    df["urls"] = [json.dumps(URL_RE.findall(TAG_RE.sub(" ", unescape(str(t)))), ensure_ascii=False) for t in df.raw]
    df = df[df.text_en.str.split().str.len() >= 5].copy()
    df["norm"] = df.text_en.map(norm_for_dedupe)
    # bỏ email trùng nhau; nếu cùng nội dung mà khác nhãn thì bỏ cả nhóm
    conflict = df.groupby("norm").label.nunique()
    df = df[~df.norm.isin(conflict[conflict > 1].index)]
    df = df.drop_duplicates("norm").copy()
    n_dedup = len(df)
    # khóa nhóm gần trùng: 30 từ đầu sau chuẩn hóa (bắt các mẫu cùng khuôn chỉ khác tên/số)
    df["group"] = df.norm.map(lambda s: " ".join(s.split()[:30]))

    rng = np.random.default_rng(C.SPLIT_SEED)
    keep = []
    for lab in (0, 1):
        sub = df[df.label == lab]
        n = min(C.N_PER_CLASS, len(sub))
        keep.append(sub.sample(n=n, random_state=C.SPLIT_SEED))
    df = pd.concat(keep).reset_index(drop=True)
    df = group_split(df, rng)
    df.insert(0, "id", np.arange(len(df)))
    # bản dịch cũ gắn theo id của lần chuẩn bị trước, không dùng lại được
    ckpt = C.PROC / "translations.jsonl"
    if ckpt.exists():
        ckpt.replace(ckpt.with_suffix(".jsonl.old"))
        print(f"Đã đổi tên bản dịch cũ thành {ckpt.name}.old (dữ liệu đã chuẩn bị lại, cần dịch lại)")
    df[["id", "source", "label", "group", "split", "urls", "text_en"]].to_csv(C.PROC / "emails_final.csv", index=False)

    print("\nSố email theo nguồn và tập:")
    print(pd.crosstab([df.source, df.label], df.split, margins=True))
    vc = df.split.value_counts()
    save_part("data", {
        "data.n_raw": n_raw, "data.n_dedup": n_dedup, "data.total": len(df),
        "data.n_phishing": int((df.label == 1).sum()), "data.n_legit": int((df.label == 0).sum()),
        "data.n_train": int(vc.get("train", 0)), "data.n_val": int(vc.get("val", 0)), "data.n_test": int(vc.get("test", 0)),
        **{f"data.source.{s}": int(n) for s, n in df.source.value_counts().items()},
    })


if __name__ == "__main__":
    main()
