"""Bước 8: đánh giá ngoài miền, không huấn luyện lại.
Cần hai file trong data/raw/ood/, mỗi file có cột text,label (1 = spam/phishing, 0 = hợp lệ):
  sms_vi.csv     spam SMS tiếng Việt (Pham & Le-Hong) đã chuyển về dạng text,label
  manual_vi.csv  120 mẫu tiếng Việt viết trực tiếp (60 phishing, 60 hợp lệ) do Claude (AI) soạn
Tập nào chưa có thì bỏ qua."""
import argparse
import importlib
import json

import joblib
import numpy as np
import pandas as pd

import config as C
from common import clean_text, metrics, read_csv_any, save_part

SETS = {"sms": "sms_vi.csv", "manual": "manual_vi.csv"}


def boot_ci(y, prob, n=C.N_BOOT, seed=0):
    rng = np.random.default_rng(seed)
    y, pred = np.asarray(y), (np.asarray(prob) >= 0.5).astype(int)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        tp = ((pred[i] == 1) & (y[i] == 1)).sum()
        fp = ((pred[i] == 1) & (y[i] == 0)).sum()
        fn = ((pred[i] == 0) & (y[i] == 1)).sum()
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return np.percentile(vals, [2.5, 97.5])


def phobert_probs(model_dir, texts, seg, batch=32):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args = json.loads((model_dir / "run_args.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    if not args.get("no_seg"):
        texts = [" ".join(seg(ln) for ln in t.split("\n") if ln.strip()) for t in texts]
    out = []
    with torch.no_grad():
        for b in range(0, len(texts), batch):
            enc = tok(texts[b:b + batch], truncation=True, max_length=min(args.get("max_len", 256), 256),
                      padding=True, return_tensors="pt").to(dev)
            out.append(torch.softmax(model(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phobert", default=f"phobert_base_s{C.SEEDS[0]}", help="thư mục mô hình trong models/")
    ap.add_argument("--backend", choices=["vncorenlp", "underthesea"], default="vncorenlp")
    args = ap.parse_args()

    res, seg = {}, None
    for name, fn in SETS.items():
        path = C.OOD_DIR / fn
        if not path.exists():
            print(f"bỏ qua {name}: chưa có {path}")
            continue
        df = read_csv_any(path)
        df["text"] = [clean_text(t) for t in df["text"].astype(str)]
        y = pd.to_numeric(df["label"]).astype(int).values
        print(f"\n{name}: {len(df)} mẫu, phân bố nhãn {np.bincount(y, minlength=2).tolist()}")
        probs = {}
        for m in ("nb", "lr"):
            probs[m] = joblib.load(C.MODELS / f"{m}_vi.joblib").predict_proba(df.text)[:, 1]
        mdir = C.MODELS / args.phobert
        if mdir.exists():
            if seg is None:
                seg = importlib.import_module("03_segment").get_segmenter(args.backend)
            probs["phobert"] = phobert_probs(mdir, list(df.text), seg)
        else:
            print(f"  chưa có mô hình {mdir}, bỏ qua PhoBERT")
        for m, p in probs.items():
            met = metrics(y, p)
            res[f"ood.{name}.{m}.f1"] = met["f1"]
            res[f"ood.{name}.{m}.rec"] = met["rec"]
            lo, hi = boot_ci(y, p)
            res[f"ood.{name}.{m}.f1_ci_low"], res[f"ood.{name}.{m}.f1_ci_high"] = lo, hi
            print(f"  {m.upper()}: F1 {met['f1']:.4f} [{lo:.4f}; {hi:.4f}], recall {met['rec']:.4f}")
        pd.DataFrame({"text": df.text, "y": y, **{f"prob_{m}": p for m, p in probs.items()}}).to_csv(
            C.PRED / f"ood_{name}.csv", index=False, encoding="utf-8-sig")
    save_part("ood", res)


if __name__ == "__main__":
    main()
