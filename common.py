"""Hàm dùng chung: đọc CSV, làm sạch văn bản, độ đo, ghi kết quả."""
import json
import random
import re
import time
from html import unescape

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

import config as C

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
TAG_RE = re.compile(r"<[^>]{1,500}>")
WS_RE = re.compile(r"[ \t\r\f\v]+")
NL_RE = re.compile(r"\n{3,}")

URL_TOKEN = "URLTOKEN"
EMAIL_TOKEN = "EMAILTOKEN"


def read_csv_any(path):
    """Đọc CSV với nhiều kiểu mã hóa; trả DataFrame."""
    last = None
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, low_memory=False, on_bad_lines="skip")
        except UnicodeDecodeError as e:
            last = e
    raise last


def find_col(df, candidates, required=True):
    low = {c.lower().strip(): c for c in df.columns}
    for c in candidates:
        if c.lower() in low:
            return low[c.lower()]
    if required:
        raise KeyError(f"Không tìm thấy cột nào trong {candidates}; các cột hiện có: {list(df.columns)}")
    return None


def clean_text(s, keep_url=False):
    """Bỏ thẻ HTML, chuẩn hóa khoảng trắng; URL và email được thay bằng ký hiệu giữ chỗ."""
    if not isinstance(s, str):
        return ""
    s = unescape(s)
    s = TAG_RE.sub(" ", s)
    if not keep_url:
        s = URL_RE.sub(f" {URL_TOKEN} ", s)
    s = EMAIL_RE.sub(f" {EMAIL_TOKEN} ", s)
    s = WS_RE.sub(" ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = NL_RE.sub("\n\n", s)
    return s.strip()


# Dấu vết của kho gốc có thể làm mô hình học "đây là kho nào" thay vì "đây có phải phishing":
# Nazario gửi tới hộp thư jose@monkey.org; Enron chứa tên công ty và mã hộp thư nội bộ (hou/ect).
SOURCE_ARTIFACTS = [
    (r"monkey\.org", "example.com"),
    (r"\bjose\b", "user"),
    (r"\benron(?:xgate)?\b", "company"),
    (r"\b(?:hou|ect)\b", " "),
]


def normalize_style(s):
    """Đưa mọi kho về cùng một kiểu trình bày: chữ thường, bỏ khoảng trắng thừa trước dấu câu
    (Enron trong Kaggle đã bị viết thường và tách dấu câu sẵn), che dấu vết nguồn."""
    s = s.replace(URL_TOKEN, "\x00u").replace(EMAIL_TOKEN, "\x00e").lower()
    for pat, rep in SOURCE_ARTIFACTS:
        s = re.sub(pat, rep, s)
    s = re.sub(r"\.(?:[ \t]*\.)+", "...", s)                 # ". . ." -> "..."
    s = re.sub(r"[ \t]+([.,!?;:%)\]])", r"\1", s)            # "word ." -> "word."
    s = re.sub(r"([(\[])[ \t]+", r"\1", s)                   # "( word" -> "(word"
    s = re.sub(r"[ \t]+'[ \t]*(s|t|re|ve|ll|d|m)\b", r"'\1", s)  # "frank ' s" -> "frank's"
    s = re.sub(r"[ \t]+", " ", s)
    return s.replace("\x00u", URL_TOKEN).replace("\x00e", EMAIL_TOKEN).strip()


def norm_for_dedupe(s):
    """Chuỗi chuẩn hóa để phát hiện email trùng hoặc gần trùng."""
    s = s.lower()
    s = re.sub(r"\d+", "0", s)
    s = re.sub(r"[^a-z0 ]+", " ", s)
    return " ".join(s.split())


def format_features(texts):
    """Đặc trưng định dạng cho đường cơ sở đối chứng: số dòng, tỷ lệ chữ hoa, số ký hiệu giữ chỗ."""
    rows = []
    for t in texts:
        t = t if isinstance(t, str) else ""
        letters = [ch for ch in t if ch.isalpha()]
        upper = sum(ch.isupper() for ch in letters) / max(len(letters), 1)
        rows.append([t.count("\n") + 1, upper, t.count(URL_TOKEN) + t.count(EMAIL_TOKEN)])
    return np.array(rows, dtype=float)


def length_feature(texts):
    return np.array([[np.log1p(len(str(t).split()))] for t in texts], dtype=float)


def metrics(y, prob, thr=0.5):
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    pred = (prob >= thr).astype(int)
    out = {
        "acc": accuracy_score(y, pred),
        "prec": precision_score(y, pred, zero_division=0),
        "rec": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    if len(set(y)) == 2:
        out["auc"] = roc_auc_score(y, prob)
        out["prauc"] = average_precision_score(y, prob)
    else:
        out["auc"] = out["prauc"] = None
    return out


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def save_part(name, d):
    """Ghi một phần kết quả (khóa phẳng dạng 'nb.f1_mean') vào outputs/results/<name>.json."""
    path = C.RES / f"{name}.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    old.update({k: (None if v is None else (float(v) if isinstance(v, (np.floating, np.integer)) else v))
                for k, v in d.items()})
    path.write_text(json.dumps(old, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ghi] {path}")


def load_split(text_col):
    df = pd.read_csv(C.PROC / "emails_final.csv")
    if text_col not in df.columns:
        raise SystemExit(f"Thiếu cột {text_col} trong emails_final.csv; hãy chạy các bước trước.")
    df[text_col] = df[text_col].fillna("").astype(str)
    return {s: df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test")}


class Timer:
    def __enter__(self):
        self.t = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.sec = time.perf_counter() - self.t
