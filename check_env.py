"""Kiểm tra máy đã sẵn sàng chạy thực nghiệm chưa: GPU, tách từ, mô hình dịch, PhoBERT (train thử vài bước).
  python check_env.py            # kiểm tra đầy đủ (lần đầu tải mô hình, vài GB)
  python check_env.py --no-mt    # bỏ qua mô hình dịch"""
import argparse
import importlib
import sys
import time
import traceback

import config as C

results = []


def check(name):
    def deco(fn):
        def run(*a, **k):
            print(f"\n=== {name}")
            try:
                fn(*a, **k)
                results.append((name, "OK"))
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                results.append((name, f"LỖI: {type(e).__name__}: {e}"[:200]))
        return run
    return deco


@check("Python và thư viện")
def libs():
    print("Python", sys.version.split()[0])
    if sys.version_info >= (3, 13):
        print("  Cảnh báo: nên dùng Python 3.10-3.12")
    for m in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "joblib", "docx", "transformers", "sentencepiece"):
        mod = importlib.import_module(m)
        print(f"  {m} {getattr(mod, '__version__', '')}")


@check("GPU (CUDA)")
def gpu():
    import torch
    print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError("torch không thấy GPU: cài lại torch bằng lệnh có --index-url .../whl/cu128")
    p = torch.cuda.get_device_properties(0)
    print(f"  {p.name}, {p.total_memory / 2**30:.1f} GB, compute capability {p.major}.{p.minor}")
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    (x @ x).sum().item()  # báo lỗi ngay nếu bản torch không hỗ trợ kiến trúc GPU này
    print("  phép nhân ma trận fp16 trên GPU: OK")


@check("Tách từ VnCoreNLP (cần Java)")
def segment():
    seg = importlib.import_module("03_segment").get_segmenter("vncorenlp")
    print("  ", seg("Ngân hàng thông báo tài khoản của quý khách đã bị khóa tạm thời."))


@check("Mô hình dịch Anh-Việt")
def translate():
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MT_MODEL, src_lang="en_XX")
    model = AutoModelForSeq2SeqLM.from_pretrained(C.MT_MODEL).to("cuda").half().eval()
    enc = tok(["Your account has been suspended. Please verify your password immediately."],
              return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(**enc, decoder_start_token_id=tok.convert_tokens_to_ids("vi_VN"), max_new_tokens=60)
    print("  ", tok.batch_decode(out, skip_special_tokens=True)[0])
    del model
    torch.cuda.empty_cache()


@check("PhoBERT: train thử vài bước")
def phobert():
    import torch
    from torch.nn import functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.PHOBERT)
    model = AutoModelForSequenceClassification.from_pretrained(C.PHOBERT, num_labels=2).to("cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=C.LR)
    scaler = torch.amp.GradScaler("cuda")
    text = "Ngân_hàng thông_báo tài_khoản của quý_khách đã bị khóa , vui_lòng xác_minh ngay . " * 20
    enc = tok([text] * C.BATCH, truncation=True, max_length=C.MAX_LEN, padding="max_length", return_tensors="pt").to("cuda")
    y = torch.randint(0, 2, (C.BATCH,), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    times = []
    for i in range(6):
        torch.cuda.synchronize()
        t = time.time()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = F.cross_entropy(model(**enc).logits.float(), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        times.append(time.time() - t)
    per = sum(times[2:]) / len(times[2:])  # bỏ 2 bước đầu (khởi động)
    steps = 7000 // C.BATCH
    print(f"  loss {loss.item():.4f}; {per:.3f} s/bước (batch {C.BATCH}, độ dài {C.MAX_LEN});"
          f" bộ nhớ GPU tối đa {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
    print(f"  ước tính ~{per * steps / 60:.0f} phút/epoch với 7.000 email huấn luyện"
          f" (len512 lâu gấp khoảng 2 lần)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-mt", action="store_true")
    args = ap.parse_args()
    libs()
    gpu()
    segment()
    if not args.no_mt:
        translate()
    phobert()
    print("\n================ TÓM TẮT")
    for name, st in results:
        print(f"  {'✔' if st == 'OK' else '✘'} {name}: {st}")
    ok = all(st == "OK" for _, st in results)
    print("\nSẵn sàng chạy thực nghiệm." if ok else "\nCòn lỗi: gửi phần LỖI ở trên để sửa.")


if __name__ == "__main__":
    main()
