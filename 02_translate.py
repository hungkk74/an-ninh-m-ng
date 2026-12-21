"""Bước 2: dịch email tiếng Anh sang tiếng Việt bằng một hệ dịch duy nhất cho cả hai lớp.
- Có thể dừng giữa chừng (Ctrl+C) và chạy lại: các email đã dịch được lưu trong translations.jsonl.
- Ký hiệu giữ chỗ URLTOKEN/EMAILTOKEN được giữ nguyên, không đưa vào mô hình dịch.
Ví dụ:  python 02_translate.py --limit 50     (thử 50 email để đo tốc độ)
        python 02_translate.py                (dịch toàn bộ rồi ghi cột text_vi)"""
import argparse
import json
import os
import re
import time

import pandas as pd

import config as C

CKPT = C.PROC / "translations.jsonl"
SPLIT_TOK = re.compile(r"(URLTOKEN|EMAILTOKEN)")
SENT = re.compile(r"(?<=[.!?;:])\s+")


def load_done():
    done = {}
    if CKPT.exists():
        for line in CKPT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["id"]] = r["text_vi"]
    return done


def units_of(text, tok):
    """Tách email thành các đoạn để dịch. Trả về khung (list dòng, mỗi dòng là list phần) và danh sách đoạn."""
    frame, units = [], []
    for line in text.split("\n"):
        parts = []
        for piece in SPLIT_TOK.split(line):
            if not piece.strip() or SPLIT_TOK.fullmatch(piece):
                parts.append(piece)
                continue
            # đoạn dài: gom câu sao cho mỗi đơn vị không vượt quá MT_MAX_TOKENS
            buf, chunks = "", []
            for s in SENT.split(piece.strip()):
                cand = (buf + " " + s).strip()
                if buf and len(tok.tokenize(cand)) > C.MT_MAX_TOKENS:
                    chunks.append(buf)
                    buf = s
                else:
                    buf = cand
            if buf:
                chunks.append(buf)
            for ch in chunks:
                parts.append(len(units))
                units.append(ch)
        frame.append(parts)
    return frame, units


def rebuild(frame, out):
    lines = []
    for parts in frame:
        seg = [out[p] if isinstance(p, int) else p for p in parts]
        lines.append(" ".join(s.strip() for s in seg if s.strip()))
    return "\n".join(lines).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="chỉ dịch N email đầu (để đo tốc độ)")
    ap.add_argument("--block", type=int, default=32, help="số email mỗi lần ghi checkpoint")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if dev == "cpu":
        torch.set_num_threads(os.cpu_count() or 4)
    print(f"Thiết bị: {dev}; mô hình: {C.MT_MODEL}")
    tok = AutoTokenizer.from_pretrained(C.MT_MODEL, src_lang="en_XX")
    model = AutoModelForSeq2SeqLM.from_pretrained(C.MT_MODEL).to(dev).eval()
    if dev == "cuda":
        model = model.half()
    vi_id = tok.convert_tokens_to_ids("vi_VN")

    df = pd.read_csv(C.PROC / "emails_final.csv")
    done = load_done()
    todo = df[~df.id.isin(done)]
    if args.limit:
        todo = todo.head(args.limit)
    print(f"Đã dịch: {len(done)}; còn lại lần này: {len(todo)}")

    t0, n_done = time.time(), 0
    with CKPT.open("a", encoding="utf-8") as fout:
        for start in range(0, len(todo), args.block):
            block = todo.iloc[start:start + args.block]
            frames, all_units, owner = [], [], []
            for i, txt in enumerate(block.text_en.astype(str)):
                fr, us = units_of(txt, tok)
                frames.append(fr)
                owner += [(i, j) for j in range(len(us))]
                all_units += us
            order = sorted(range(len(all_units)), key=lambda k: len(all_units[k]))
            trans = [None] * len(all_units)
            for b in range(0, len(order), C.MT_BATCH):
                idx = order[b:b + C.MT_BATCH]
                enc = tok([all_units[k] for k in idx], return_tensors="pt", padding=True,
                          truncation=True, max_length=C.MT_MAX_TOKENS + 20).to(dev)
                with torch.no_grad():
                    gen = model.generate(**enc, decoder_start_token_id=vi_id, num_beams=C.MT_BEAMS,
                                         max_new_tokens=int(C.MT_MAX_TOKENS * 1.6) + 10)
                for k, s in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
                    trans[k] = s
            per_email = [dict() for _ in range(len(block))]
            for (i, j), s in zip(owner, trans):
                per_email[i][j] = s
            for (eid, fr, out) in zip(block.id, frames, per_email):
                fout.write(json.dumps({"id": int(eid), "text_vi": rebuild(fr, out)}, ensure_ascii=False) + "\n")
            fout.flush()
            n_done += len(block)
            el = time.time() - t0
            eta = el / n_done * (len(todo) - n_done)
            print(f"  {n_done}/{len(todo)} email; {el / n_done:.2f} s/email; còn khoảng {eta / 3600:.1f} giờ", flush=True)

    done = load_done()
    if len(done) < len(df):
        print(f"Mới dịch {len(done)}/{len(df)} email. Chạy lại lệnh để dịch tiếp.")
        return
    df["text_vi"] = df.id.map(done)
    df.to_csv(C.PROC / "emails_final.csv", index=False)
    # 100 cặp ngẫu nhiên để nhóm chấm tay chất lượng dịch (điền 1/0 vào cột 'ok')
    chk = df.sample(n=min(100, len(df)), random_state=0)[["id", "label", "text_en", "text_vi"]]
    chk["ok"] = ""
    chk.to_csv(C.PROC / "translation_check.csv", index=False, encoding="utf-8-sig")
    print("Đã ghi cột text_vi và file translation_check.csv để chấm tay.")


if __name__ == "__main__":
    main()
