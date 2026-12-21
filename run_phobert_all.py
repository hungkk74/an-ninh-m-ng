"""Chạy tất cả các lần huấn luyện PhoBERT cần cho báo cáo; lần nào đã có kết quả thì bỏ qua (chạy lại được).
  python run_phobert_all.py                 # cơ sở x 3 seed + 5 đối chứng (seed 42)
  python run_phobert_all.py --only base     # chỉ cấu hình cơ sở
  python run_phobert_all.py --lc            # thêm learning curve của PhoBERT (25%, 50%, 75% dữ liệu)"""
import argparse
import subprocess
import sys

import config as C

ABLATIONS = {
    "no_seg": ["--no_seg"],
    "len128": ["--max_len", "128"],
    "len512": ["--max_len", "512"],
    "keep_url": ["--keep_url"],
    "class_weight": ["--class_weight"],
}


def run(tag, seed, extra, save=False):
    if (C.RES / "runs" / f"phobert_{tag}_s{seed}.json").exists():
        print(f"bỏ qua {tag} seed {seed} (đã có)")
        return
    cmd = [sys.executable, "05_phobert.py", "--seed", str(seed), "--tag", tag, *extra] + (["--save_model"] if save else [])
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=C.ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["base", "ablation"], default=None)
    ap.add_argument("--lc", action="store_true")
    ap.add_argument("--ablation_all_seeds", action="store_true", help="chạy đối chứng với cả 3 seed (lâu gấp 3)")
    args = ap.parse_args()
    if args.only in (None, "base"):
        for i, s in enumerate(C.SEEDS):
            run("base", s, [], save=(i == 0))  # lưu mô hình seed đầu để đánh giá ngoài miền
    if args.only in (None, "ablation"):
        seeds = C.SEEDS if args.ablation_all_seeds else C.SEEDS[:1]
        for tag, extra in ABLATIONS.items():
            for s in seeds:
                run(tag, s, extra)
    if args.lc:
        for frac in (0.25, 0.5, 0.75):
            run(f"lc{int(frac * 100)}", C.SEEDS[0], ["--train_frac", str(frac)])


if __name__ == "__main__":
    main()
