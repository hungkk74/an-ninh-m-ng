"""Bước 5: tinh chỉnh PhoBERT cho phân loại email (một lần chạy = một cấu hình + một seed).
Ví dụ:
  python 05_phobert.py --seed 42 --save_model          # cấu hình cơ sở
  python 05_phobert.py --seed 42 --no_seg --tag no_seg  # đối chứng: không tách từ
  python 05_phobert.py --seed 42 --max_len 512 --tag len512
Thường không gọi trực tiếp mà dùng run_phobert_all.py."""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd

import config as C
from common import URL_TOKEN, load_split, metrics, set_seed

POS_MAX = 256  # PhoBERT nhận tối đa 256 token mỗi đoạn (kể cả <s>, </s>)


def reinsert_urls(text, urls_json):
    urls = json.loads(urls_json) if isinstance(urls_json, str) and urls_json else []
    parts = text.split(URL_TOKEN)
    out = parts[0]
    for i, rest in enumerate(parts[1:]):
        out += (urls[i] if i < len(urls) else URL_TOKEN) + rest
    return out


def encode(tok, texts, max_len):
    """Mã hóa văn bản thành (N, n_chunk, L). Với max_len > 256, văn bản được chia thành nhiều đoạn 256 token."""
    L = min(max_len, POS_MAX)
    n_chunk = max(1, math.ceil(max_len / POS_MAX))
    body = L - 2
    ids = np.full((len(texts), n_chunk, L), tok.pad_token_id, dtype=np.int64)
    mask = np.zeros((len(texts), n_chunk, L), dtype=np.int64)
    for i, t in enumerate(texts):
        toks = tok(t, add_special_tokens=False, truncation=False)["input_ids"][: body * n_chunk]
        for c in range(n_chunk):
            piece = toks[c * body:(c + 1) * body]
            if c > 0 and not piece:
                break
            seq = [tok.cls_token_id] + piece + [tok.sep_token_id]
            ids[i, c, :len(seq)] = seq
            mask[i, c, :len(seq)] = 1
    return ids, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--max_len", type=int, default=C.MAX_LEN)
    ap.add_argument("--no_seg", action="store_true")
    ap.add_argument("--keep_url", action="store_true")
    ap.add_argument("--class_weight", action="store_true")
    ap.add_argument("--train_frac", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch", type=int, default=C.BATCH)
    ap.add_argument("--model", default=C.PHOBERT)
    ap.add_argument("--save_model", action="store_true")
    args = ap.parse_args()

    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    use_amp = dev == "cuda"
    run = f"phobert_{args.tag}_s{args.seed}"
    print(f"== {run} trên {dev}")

    col = "text_vi" if args.no_seg else "text_vi_seg"
    d = load_split(col)
    if args.train_frac < 1:
        d["train"] = d["train"].groupby("label", group_keys=False).sample(frac=args.train_frac, random_state=args.seed)

    def texts(df):
        t = df[col].str.replace("\n", " ", regex=False)
        if args.keep_url:
            t = [reinsert_urls(a, b) for a, b in zip(t, df.urls)]
        return list(t)

    tok = AutoTokenizer.from_pretrained(args.model)
    enc = {s: encode(tok, texts(d[s]), args.max_len) for s in ("train", "val", "test")}
    ys = {s: d[s].label.values.astype(np.int64) for s in d}

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2).to(dev)
    weight = None
    if args.class_weight:
        cnt = np.bincount(ys["train"], minlength=2)
        weight = torch.tensor(len(ys["train"]) / (2 * cnt), dtype=torch.float32, device=dev)

    def forward(ids, mask):
        B, Ck, L = ids.shape
        logits = model(input_ids=ids.view(-1, L), attention_mask=mask.view(-1, L)).logits.view(B, Ck, 2)
        valid = (mask[:, :, 0] > 0).float().unsqueeze(-1)  # đoạn rỗng không tính
        return (logits * valid).sum(1) / valid.sum(1).clamp(min=1)

    def batches(split, shuffle):
        n = len(ys[split])
        order = np.random.permutation(n) if shuffle else np.arange(n)
        for b in range(0, n, args.batch):
            i = order[b:b + args.batch]
            yield (torch.from_numpy(enc[split][0][i]).to(dev), torch.from_numpy(enc[split][1][i]).to(dev),
                   torch.from_numpy(ys[split][i]).to(dev))

    def predict(split):
        model.eval()
        probs, loss_sum = [], 0.0
        with torch.no_grad():
            for ids, mask, y in batches(split, False):
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                    lg = forward(ids, mask)
                loss_sum += F.cross_entropy(lg.float(), y, weight=weight, reduction="sum").item()
                probs.append(torch.softmax(lg.float(), -1)[:, 1].cpu().numpy())
        return np.concatenate(probs), loss_sum / len(ys[split])

    opt = torch.optim.AdamW(model.parameters(), lr=C.LR, weight_decay=C.WEIGHT_DECAY)
    steps = math.ceil(len(ys["train"]) / args.batch) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(C.WARMUP * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    hist, best_f1, best_state, bad = [], -1, None, 0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n, t_ep = 0.0, 0, time.time()
        for step, (ids, mask, y) in enumerate(batches("train", True), 1):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = F.cross_entropy(forward(ids, mask).float(), y, weight=weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
            if step == 20 and ep == 1:
                per = (time.time() - t_ep) / 20
                print(f"  ~{per:.2f} s/bước -> khoảng {per * steps / 60:.0f} phút cho {args.epochs} epoch", flush=True)
        pv, vloss = predict("val")
        vf1 = metrics(ys["val"], pv)["f1"]
        hist.append({"epoch": ep, "train_loss": tot / n, "val_loss": vloss, "val_f1": vf1})
        print(f"  epoch {ep}: train_loss {tot / n:.4f}  val_loss {vloss:.4f}  val_F1 {vf1:.4f}", flush=True)
        if vf1 > best_f1:
            best_f1, bad = vf1, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= C.PATIENCE:
                print("  dừng sớm")
                break
    train_min = (time.time() - t0) / 60

    model.load_state_dict(best_state)
    t1 = time.time()
    pt, _ = predict("test")
    infer_ms = (time.time() - t1) / len(pt) * 1000
    met = metrics(ys["test"], pt)
    print("  TEST: " + ", ".join(f"{k}={v:.4f}" for k, v in met.items() if v is not None))

    pd.DataFrame({"id": d["test"].id, "y": ys["test"], "prob": pt}).to_csv(C.PRED / f"{run}.csv", index=False)
    (C.RES / "runs").mkdir(exist_ok=True)
    (C.RES / "runs" / f"{run}.json").write_text(json.dumps({
        "tag": args.tag, "seed": args.seed, "args": vars(args), "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "n_train": int(len(ys["train"])), "best_val_f1": best_f1, "history": hist,
        "train_min": train_min, "infer_ms": infer_ms, "test": met}, indent=2), encoding="utf-8")
    if args.save_model:
        out = C.MODELS / run
        model.save_pretrained(out)
        tok.save_pretrained(out)
        (out / "run_args.json").write_text(json.dumps(vars(args)), encoding="utf-8")
        print(f"  đã lưu mô hình vào {out}")


if __name__ == "__main__":
    main()
