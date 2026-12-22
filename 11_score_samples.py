"""Chấm các bộ test của bảng tính demo bằng đúng các mô hình mà demo.py dùng.
Đầu vào: data/demo_tests/*.csv (tap_kiem_tra: stt,id,label | email_*: stt,text,label | url: stt,url,label)
Đầu ra: outputs/demo_scores/<tên>.csv với xác suất phishing (%) của từng mô hình.
  python 11_score_samples.py"""
import pandas as pd

import config as C
from common import read_csv_any
from demo import Detector

IN = C.DATA / "demo_tests"
OUT = C.OUT / "demo_scores"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    det = Detector()
    emails = pd.read_csv(C.PROC / "emails_final.csv").set_index("id")
    for path in sorted(IN.glob("*.csv")):
        df = read_csv_any(path)
        rows = []
        for _, r in df.iterrows():
            if "url" in df.columns:
                s = det.url_scores(str(r.url))
            else:
                text = emails.loc[int(r.id), "text_vi"] if "id" in df.columns else str(r.text)
                s = det.email_scores(str(text))
            rows.append({"stt": r.stt, "label": r.label, **{k: round(v * 100, 1) for k, v in s.items()}})
        res = pd.DataFrame(rows)
        res.to_csv(OUT / path.name, index=False, encoding="utf-8-sig")
        print(f"\n{path.name}:\n{res.to_string(index=False)}")


if __name__ == "__main__":
    main()
