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


VNCORENLP_URL = "https://raw.githubusercontent.com/vncorenlp/VnCoreNLP/master/"
# chỉ cần jar và mô hình tách từ; tải bằng Python vì py_vncorenlp.download_model gọi wget (Windows không có)
VNCORENLP_FILES = ["VnCoreNLP-1.2.jar", "models/wordsegmenter/vi-vocab", "models/wordsegmenter/wordsegmenter.rdr"]


def download_vncorenlp():
    import urllib.request
    for rel in VNCORENLP_FILES:
        dst = VNCORENLP_DIR / rel
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  tải {rel} ...", flush=True)
        urllib.request.urlretrieve(VNCORENLP_URL + rel, dst)


def ensure_java_home():
    """pyjnius cần JAVA_HOME; nếu chưa đặt thì thử tìm JDK ở các vị trí cài đặt thường gặp trên Windows."""
    if os.environ.get("JAVA_HOME"):
        return
    roots = [Path(os.environ.get(v, "")) / d for v in ("ProgramFiles", "ProgramFiles(x86)")
             for d in ("Java", "Eclipse Adoptium", "Microsoft", "Zulu", "Amazon Corretto")] + [Path.home() / ".jdks"]
    for root in roots:
        if not root.is_dir():
            continue
        for jdk in sorted(root.iterdir(), reverse=True):
            if (jdk / "bin" / "server" / "jvm.dll").exists() or (jdk / "lib" / "server" / "jvm.dll").exists() \
                    or (jdk / "bin" / "java.exe").exists():
                os.environ["JAVA_HOME"] = str(jdk)
                print(f"  JAVA_HOME = {jdk}")
                return
    print("  Không tìm thấy JDK: hãy đặt biến môi trường JAVA_HOME trỏ tới thư mục JDK")


def get_segmenter(backend):
    if backend == "vncorenlp":
        download_vncorenlp()
        ensure_java_home()
        import py_vncorenlp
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
