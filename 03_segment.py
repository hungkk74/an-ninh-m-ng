"""Bước 3: tách từ tiếng Việt cho PhoBERT (cột text_vi_seg).
Mặc định dùng RDRSegmenter của VnCoreNLP (cùng bộ tách từ lúc tiền huấn luyện PhoBERT, cần Java).
Nếu máy không có Java: python 03_segment.py --backend underthesea  (phải ghi rõ trong báo cáo)."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import config as C
from common import save_part

# để ngoài thư mục dự án: đường dẫn có dấu tiếng Việt có thể làm Java lỗi
VNCORENLP_DIR = Path.home() / "vncorenlp"


def get_segmenter(backend):
    if backend == "vncorenlp":
        import py_vncorenlp
        VNCORENLP_DIR.mkdir(exist_ok=True)
        if not (VNCORENLP_DIR / "VnCoreNLP-1.2.jar").exists():
            py_vncorenlp.download_model(save_dir=str(VNCORENLP_DIR))
        cwd = os.getcwd()
        seg = py_vncorenlp.VnCoreNLP(annotators=["wseg"], save_dir=str(VNCORENLP_DIR))
        os.chdir(cwd)  # thư viện tự đổi thư mục làm việc
        return lambda line: " ".join(seg.word_segment(line))
    from underthesea import word_tokenize
    return lambda line: word_tokenize(line, format="text")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["vncorenlp", "underthesea"], default="vncorenlp")
    args = ap.parse_args()
    seg = get_segmenter(args.backend)

    df = pd.read_csv(C.PROC / "emails_final.csv")
    if "text_vi" not in df.columns:
        raise SystemExit("Chưa có cột text_vi: chạy 02_translate.py trước.")
    df["text_vi"] = df.text_vi.fillna("").astype(str)
    out = []
    for i, t in enumerate(df.text_vi):
        lines = [ln for ln in t.split("\n") if ln.strip()]
        out.append(" ".join(seg(ln) for ln in lines))
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(df)}", flush=True)
    df["text_vi_seg"] = out
    df.to_csv(C.PROC / "emails_final.csv", index=False)

    n_words = df.text_vi.str.split().str.len()
    save_part("data", {"data.len_mean": float(n_words.mean()), "data.len_median": float(np.median(n_words)),
                       "data.segmenter": args.backend})
    print(f"Xong. Độ dài trung bình {n_words.mean():.1f} âm tiết, trung vị {np.median(n_words):.0f}.")


if __name__ == "__main__":
    main()
