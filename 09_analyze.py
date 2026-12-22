"""Bước 9: tổng hợp kết quả, kiểm định thống kê, phân tích lỗi và vẽ Hình 3.3-3.7.
Kết quả: outputs/results.json (mọi khóa dùng trong báo cáo), outputs/figures/*.png, outputs/errors.csv."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import binomtest, chi2  # noqa: E402
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

import config as C  # noqa: E402
from common import metrics, read_csv_any  # noqa: E402

# Bảng màu: 3 ô đầu của bảng màu tham chiếu (đã kiểm tra phân biệt được với người mù màu), nền trắng
COL = {"NB": "#257de0", "LR": "#f47230", "PhoBERT": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2, "savefig.dpi": 300,
    "legend.frameon": False,
})


def load_parts():
    res = {}
    for p in sorted(C.RES.glob("*.json")):
        res.update(json.loads(p.read_text(encoding="utf-8")))
    return res


def load_runs():
    runs = []
    for p in sorted((C.RES / "runs").glob("*.json")) if (C.RES / "runs").exists() else []:
        runs.append(json.loads(p.read_text(encoding="utf-8")))
    return runs


def pred(name):
    p = C.PRED / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def mcnemar(y, pa, pb):
    """So sánh hai mô hình trên cùng tập kiểm tra (công thức 2.13); b+c < 25 thì dùng kiểm định nhị thức chính xác."""
    ca, cb = (pa >= 0.5) == y, (pb >= 0.5) == y
    b, c = int((ca & ~cb).sum()), int((~ca & cb).sum())
    if b + c == 0:
        return b, c, 1.0
    if b + c < 25:
        return b, c, binomtest(b, b + c, 0.5).pvalue
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return b, c, float(chi2.sf(stat, 1))


def boot_f1_diff(y, pa, pb, groups, n=C.N_BOOT, seed=0):
    """Khoảng tin cậy 95% của F1(a) - F1(b), lấy mẫu lại theo nhóm gần trùng."""
    rng = np.random.default_rng(seed)
    ya, yb = (pa >= 0.5).astype(int), (pb >= 0.5).astype(int)
    uniq, inv = np.unique(groups, return_inverse=True)
    idx_by_g = [np.where(inv == g)[0] for g in range(len(uniq))]

    def f1(yt, yp):
        tp = ((yp == 1) & (yt == 1)).sum()
        return 2 * tp / max(2 * tp + ((yp == 1) & (yt == 0)).sum() + ((yp == 0) & (yt == 1)).sum(), 1)
    diffs = []
    for _ in range(n):
        gs = rng.integers(0, len(uniq), len(uniq))
        i = np.concatenate([idx_by_g[g] for g in gs])
        diffs.append(f1(y[i], ya[i]) - f1(y[i], yb[i]))
    return f1(y, ya) - f1(y, yb), *np.percentile(diffs, [2.5, 97.5])


def vn(x, d=3):
    """Số thập phân kiểu Việt Nam (dấu phẩy) cho nhãn trên hình."""
    return f"{x:.{d}f}".replace(".", ",")


def vn_axes(ax):
    fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)


def legend_below(ax, n):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=n)


def save(fig, name):
    for ax in fig.axes:
        if ax.get_xlabel() not in ("Nhãn dự đoán",):
            vn_axes(ax)
    fig.tight_layout()
    path = C.FIG / name
    fig.savefig(path)
    plt.close(fig)
    print(f"[hình] {path}")


def main():
    res = load_parts()
    runs = load_runs()

    # ---- PhoBERT: trung bình ± độ lệch chuẩn qua các seed của cấu hình cơ sở; đối chứng: trung bình các seed có ----
    base = [r for r in runs if r["tag"] == "base"]
    if base:
        for k in ("acc", "prec", "rec", "f1", "auc", "prauc"):
            v = [r["test"][k] for r in base]
            res[f"phobert.{k}_mean"] = float(np.mean(v))
            res[f"phobert.{k}_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
        res["phobert.train_min"] = float(np.mean([r["train_min"] for r in base]))
        res["phobert.infer_ms"] = float(np.mean([r["infer_ms"] for r in base]))
        res["phobert.n_seeds"] = len(base)
        res["phobert.gpu"] = base[0].get("gpu") or "CPU"
    for tag in ("no_seg", "len128", "len512", "keep_url", "class_weight"):
        v = [r["test"]["f1"] for r in runs if r["tag"] == tag]
        if v:
            res[f"ablation.{tag}.f1"] = float(np.mean(v))

    # ---- dự đoán trên tập kiểm tra ----
    emails = pd.read_csv(C.PROC / "emails_final.csv")
    P = {"NB": pred("vi_nb"), "LR": pred("vi_lr")}
    first_base = f"phobert_base_s{C.SEEDS[0]}"
    if pred(first_base) is not None:
        P["PhoBERT"] = pred(first_base)
    P = {k: v for k, v in P.items() if v is not None}
    if not P:
        raise SystemExit("Chưa có dự đoán nào: chạy 04_baselines.py (và run_phobert_all.py) trước.")
    ref = next(iter(P.values()))[["id", "y"]]
    for k in P:
        P[k] = ref.merge(P[k][["id", "prob"]], on="id", how="left")
    y = ref.y.values

    # ---- kiểm định McNemar và bootstrap: PhoBERT so với LR ----
    if "PhoBERT" in P and "LR" in P:
        b, c, p = mcnemar(y, P["PhoBERT"].prob.values, P["LR"].prob.values)
        groups = ref.merge(emails[["id", "group"]], on="id").group.values
        d, lo, hi = boot_f1_diff(y, P["PhoBERT"].prob.values, P["LR"].prob.values, groups)
        res.update({"stat.mcnemar_b": b, "stat.mcnemar_c": c, "stat.mcnemar_p": float(p),
                    "stat.f1_diff": float(d), "stat.f1_diff_ci_low": float(lo), "stat.f1_diff_ci_high": float(hi)})
        print(f"McNemar PhoBERT vs LR: b={b}, c={c}, p={p:.4g}; F1 chênh {d:.4f} [{lo:.4f}; {hi:.4f}]")

    # ---- tỷ lệ bản dịch đạt (sau khi nhóm chấm tay cột ok trong translation_check.csv) ----
    chk = C.PROC / "translation_check.csv"
    if chk.exists():
        ok = pd.to_numeric(read_csv_any(chk)["ok"], errors="coerce").dropna()
        if len(ok):
            res["translation.good_rate"] = float(ok.mean())
            res["translation.n_checked"] = int(len(ok))

    # ---- phân tích lỗi trên mô hình tốt nhất (F1 kiểm tra cao nhất) ----
    f1s = {k: metrics(y, v.prob.values)["f1"] for k, v in P.items()}
    best = max(f1s, key=f1s.get)
    res["error.best_model"] = best
    pb = P[best].merge(emails[["id", "source", "text_vi", "text_en"]], on="id")
    pb["pred"] = (pb.prob >= 0.5).astype(int)
    err = pb[pb.pred != pb.y].copy()
    err["loai"] = np.where(err.y == 0, "FP (hợp lệ bị báo phishing)", "FN (phishing bị bỏ sót)")
    err["nguyen_nhan"] = ""  # nhóm điền tay: văn phong dịch / thiếu ngữ cảnh / từ khóa gây nhiễu / ...
    old_err = C.OUT / "errors.csv"
    if old_err.exists():  # giữ lại nguyên nhân đã điền ở lần chạy trước
        prev = read_csv_any(old_err)
        if {"id", "nguyen_nhan"} <= set(prev.columns):
            note = prev.dropna(subset=["nguyen_nhan"]).set_index("id")["nguyen_nhan"].astype(str)
            err["nguyen_nhan"] = err["id"].map(note).fillna("")
    err[["id", "source", "loai", "y", "prob", "nguyen_nhan", "text_vi", "text_en"]].to_csv(
        C.OUT / "errors.csv", index=False, encoding="utf-8-sig")
    res["error.n_fp"] = int(((pb.pred == 1) & (pb.y == 0)).sum())
    res["error.n_fn"] = int(((pb.pred == 0) & (pb.y == 1)).sum())
    print(f"Mô hình tốt nhất: {best} (F1 {f1s[best]:.4f}); FP={res['error.n_fp']}, FN={res['error.n_fn']}")

    # ---- Hình 3.3: loss của PhoBERT ----
    r0 = next((r for r in base if r["seed"] == C.SEEDS[0]), base[0] if base else None)
    if r0:
        h = pd.DataFrame(r0["history"])
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.plot(h.epoch, h.train_loss, marker="o", color=COL["NB"], label="Huấn luyện")
        ax.plot(h.epoch, h.val_loss, marker="o", color=COL["LR"], label="Kiểm định")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (cross-entropy)")
        ax.set_xticks(h.epoch)
        legend_below(ax, 2)
        save(fig, "hinh_3_3_loss_phobert.png")

    # ---- Hình 3.4: ma trận nhầm lẫn của mô hình tốt nhất ----
    cm = confusion_matrix(pb.y, pb.pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center", fontsize=12,
                color="white" if v > cm.max() / 2 else INK)
    ax.set_xticks([0, 1], ["Hợp lệ", "Phishing"])
    ax.set_yticks([0, 1], ["Hợp lệ", "Phishing"])
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(best, fontsize=10, color=INK2)
    save(fig, "hinh_3_4_confusion_matrix.png")

    # ---- Hình 3.5 và 3.6: ROC và Precision-Recall ----
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    for k, v in P.items():
        fpr, tpr, _ = roc_curve(y, v.prob)
        ax.plot(fpr, tpr, color=COL[k], label=f"{k} (AUC = {vn(metrics(y, v.prob)['auc'])})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2)
    ax.set_xlabel("Tỷ lệ dương tính giả (FPR)")
    ax.set_ylabel("Tỷ lệ dương tính thật (TPR)")
    legend_below(ax, 1)
    save(fig, "hinh_3_5_roc.png")

    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    for k, v in P.items():
        pr, rc, _ = precision_recall_curve(y, v.prob)
        ax.plot(rc, pr, color=COL[k], label=f"{k} (PR-AUC = {vn(metrics(y, v.prob)['prauc'])})")
    ax.axhline(y.mean(), ls="--", lw=1, color=INK2)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    legend_below(ax, 1)
    save(fig, "hinh_3_6_precision_recall.png")

    # ---- Hình 3.7: learning curve ----
    lc_path = C.OUT / "learning_curve_sklearn.csv"
    if lc_path.exists():
        lc = pd.read_csv(lc_path)
        n_full = int(lc.n.max())
        pts = [(r["n_train"], r["test"]["f1"]) for r in runs if r["tag"].startswith("lc")]
        if r0:
            pts.append((r0["n_train"], r0["test"]["f1"]))
        if len(pts) > 1:
            lc = pd.concat([lc, pd.DataFrame([{"model": "PhoBERT", "n": n, "f1": f} for n, f in sorted(pts)])])
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for k in [m for m in COL if m in set(lc.model)]:
            g = lc[lc.model == k].sort_values("n")
            ax.plot(g.n, g.f1, marker="o", color=COL[k], label=k)
        ax.set_xlabel(f"Số email huấn luyện (toàn bộ = {n_full})")
        ax.set_ylabel("F1 trên tập kiểm tra")
        legend_below(ax, lc.model.nunique())
        save(fig, "hinh_3_7_learning_curve.png")

    out = C.OUT / "results.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ghi] {out} ({len(res)} khóa)")


if __name__ == "__main__":
    main()
