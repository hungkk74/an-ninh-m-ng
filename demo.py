"""Demo: nhập email tiếng Việt hoặc URL, xem dự đoán của các mô hình đã huấn luyện.
  python demo.py          # mở giao diện web trên trình duyệt (http://127.0.0.1:7860)
  python demo.py --cli    # chế độ dòng lệnh, không cần trình duyệt
Cần chạy trước: 04_baselines.py (NB, LR), run_phobert_all.py (PhoBERT), 07_url_model.py (URL)."""
import argparse
import importlib
import json
import re
from email import message_from_bytes, policy
from html import unescape
from pathlib import Path

import joblib
import numpy as np

import config as C
from common import TAG_RE, URL_RE, clean_text
from url_features import url_matrix

PHOBERT_DIR = C.MODELS / f"phobert_base_s{C.SEEDS[0]}"
THR = 0.5


class Detector:
    def __init__(self, backend="vncorenlp"):
        self.email = {}
        for name in ("nb", "lr"):
            p = C.MODELS / f"{name}_vi.joblib"
            if p.exists():
                self.email[name.upper()] = joblib.load(p)
        self.url = {}
        for name in ("lr", "rf"):
            p = C.MODELS / f"url_{name}.joblib"
            if p.exists():
                self.url[name.upper()] = joblib.load(p)
        self.phobert = None
        if PHOBERT_DIR.exists():
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.torch = torch
            self.dev = "cuda" if torch.cuda.is_available() else "cpu"
            self.tok = AutoTokenizer.from_pretrained(PHOBERT_DIR)
            self.phobert = AutoModelForSequenceClassification.from_pretrained(PHOBERT_DIR).to(self.dev).eval()
            self.args = json.loads((PHOBERT_DIR / "run_args.json").read_text(encoding="utf-8"))
            self.seg = None if self.args.get("no_seg") else importlib.import_module("03_segment").get_segmenter(backend)
        loaded = list(self.email) + (["PhoBERT"] if self.phobert else []) + [f"URL-{k}" for k in self.url]
        print("Đã nạp mô hình:", ", ".join(loaded) or "chưa có mô hình nào")

    def email_scores(self, text):
        x = clean_text(text)  # thay URL/email bằng ký hiệu giữ chỗ như lúc huấn luyện
        out = {k: float(m.predict_proba([x])[0, 1]) for k, m in self.email.items()}
        if self.phobert is not None:
            t = " ".join(self.seg(ln) for ln in x.split("\n") if ln.strip()) if self.seg else x.replace("\n", " ")
            enc = self.tok([t], truncation=True, max_length=min(self.args.get("max_len", 256), 256),
                           return_tensors="pt").to(self.dev)
            with self.torch.no_grad():
                out["PhoBERT"] = float(self.torch.softmax(self.phobert(**enc).logits.float(), -1)[0, 1])
        return out

    def url_scores(self, url):
        X = np.array(url_matrix([url]), dtype=float)
        return {k: float(m.predict_proba(X)[0, 1]) for k, m in self.url.items()}


def verdict(p):
    return "🔴 Phishing" if p >= THR else "🟢 Hợp lệ"


def table(scores, title):
    if not scores:
        return f"**{title}:** chưa có mô hình (hãy chạy các bước huấn luyện trước)."
    rows = "\n".join(f"| {k} | {p:.1%} | {verdict(p)} |" for k, p in scores.items())
    return f"**{title}**\n\n| Mô hình | Xác suất phishing | Kết luận |\n|---|---|---|\n{rows}"


def analyze_email(det, text):
    if not text.strip():
        return "Hãy nhập nội dung email."
    parts = [table(det.email_scores(text), "Nội dung email")]
    urls = list(dict.fromkeys(u.rstrip(".,;:!?)\"'") for u in URL_RE.findall(text)))[:5]
    for u in urls:
        parts.append(table(det.url_scores(u), f"URL trong email: `{u}`"))
    return "\n\n".join(parts)


def analyze_url(det, url):
    return table(det.url_scores(url.strip()), f"URL: `{url.strip()}`") if url.strip() else "Hãy nhập URL."


EXAMPLES = [
    "Kính gửi quý khách, tài khoản ngân hàng của quý khách đã bị tạm khóa do phát hiện đăng nhập bất thường. "
    "Vui lòng xác minh thông tin trong vòng 24 giờ tại http://vietcombank-xacminh.online để tránh bị khóa vĩnh viễn.",
    "Chào anh, em gửi lại biên bản cuộc họp sáng nay và lịch triển khai dự án tuần sau. "
    "Anh xem giúp em phần ngân sách rồi phản hồi trước thứ sáu nhé.",
]


def read_upload(path):
    """Đọc file .eml (lấy tiêu đề + phần thân, ưu tiên text/plain) hoặc .txt."""
    if not path:
        return ""
    p = Path(path)
    raw = p.read_bytes()
    if p.suffix.lower() == ".eml":
        msg = message_from_bytes(raw, policy=policy.default)
        body = msg.get_body(preferencelist=("plain", "html"))
        text = body.get_content() if body is not None else ""
        if body is not None and body.get_content_subtype() == "html":
            text = unescape(TAG_RE.sub(" ", re.sub(r"(?i)<br\s*/?>|</p>|</div>", "\n", text)))
            text = "\n".join(" ".join(ln.split()) for ln in text.splitlines() if ln.strip())
        return f"{msg.get('subject', '')}\n{text}".strip()
    for enc in ("utf-8", "utf-8-sig", "cp1258", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return ""


class TestSet:
    """Email tiếng Việt trong tập kiểm tra (mô hình chưa thấy khi huấn luyện), kèm nhãn thật."""

    def __init__(self):
        import pandas as pd
        path = C.PROC / "emails_final.csv"
        self.df = None
        if path.exists():
            df = pd.read_csv(path)
            self.df = df[df.split == "test"].reset_index(drop=True) if "text_vi" in df else None

    def pick(self, kind, idx=None):
        if self.df is None:
            return "", "Chưa có tập kiểm tra (chạy 01-03 trước).", None
        d = self.df
        if kind == "Phishing":
            d = d[d.label == 1]
        elif kind == "Hợp lệ":
            d = d[d.label == 0]
        row = d.sample(1).iloc[0] if idx is None else self.df[self.df.id == int(idx)]
        if idx is not None:
            if row.empty:
                return "", f"Không có email id {int(idx)} trong tập kiểm tra.", None
            row = row.iloc[0]
        info = (f"**id {row.id}** · nguồn gốc: {row.source} · nhãn thật: "
                f"{'🔴 Phishing' if row.label == 1 else '🟢 Hợp lệ'}")
        return str(row.text_vi), info, int(row.id)


def run_cli(det):
    print("Nhập email hoặc URL (một dòng), Enter để kiểm tra, gõ 'q' để thoát.")
    while True:
        s = input("\n> ").strip()
        if s.lower() in ("q", "quit", "exit"):
            break
        is_url = " " not in s and ("." in s or "://" in s)
        print(analyze_url(det, s) if is_url else analyze_email(det, s))


def run_web(det):
    import gradio as gr
    ts = TestSet()
    with gr.Blocks(title="Phát hiện phishing tiếng Việt") as app:
        gr.Markdown("# Phát hiện email và URL lừa đảo (phishing) tiếng Việt\n"
                    "So sánh Naive Bayes, Logistic Regression và PhoBERT. Ngưỡng quyết định 0,5. "
                    "Kết quả chỉ mang tính tham khảo.")
        with gr.Tab("Email"):
            inp = gr.Textbox(lines=8, label="Nội dung email (tiếng Việt)")
            btn = gr.Button("Kiểm tra", variant="primary")
            out = gr.Markdown()
            gr.Examples(EXAMPLES, inputs=inp)
            up = gr.File(label="Hoặc tải lên file email (.eml) / văn bản (.txt)", file_types=[".eml", ".txt"])
            btn.click(lambda t: analyze_email(det, t), inp, out)
            up.upload(read_upload, up, inp).then(lambda t: analyze_email(det, t), inp, out)
        with gr.Tab("Email từ tập kiểm tra"):
            gr.Markdown("Chọn email trong tập kiểm tra (mô hình chưa thấy khi huấn luyện) để so sánh dự đoán với nhãn thật.")
            with gr.Row():
                kind = gr.Radio(["Tất cả", "Phishing", "Hợp lệ"], value="Tất cả", label="Loại")
                rnd = gr.Button("Lấy ngẫu nhiên", variant="primary")
            with gr.Row():
                eid = gr.Number(label="Hoặc nhập id email", precision=0)
                by_id = gr.Button("Lấy theo id")
            info = gr.Markdown()
            ttext = gr.Textbox(lines=8, label="Nội dung email (bản tiếng Việt)")
            tout = gr.Markdown()

            def show(kind_, idx=None):
                text, meta, _ = ts.pick(kind_, idx)
                return text, meta, analyze_email(det, text) if text else ""
            rnd.click(lambda k: show(k), kind, [ttext, info, tout])
            by_id.click(lambda k, i: show(k, i) if i is not None else ("", "Hãy nhập id email.", ""),
                        [kind, eid], [ttext, info, tout])
        with gr.Tab("URL"):
            uin = gr.Textbox(label="URL", placeholder="http://vd-xacminh-taikhoan.online/login")
            ubtn = gr.Button("Kiểm tra", variant="primary")
            uout = gr.Markdown()
            gr.Examples(["http://vietcombank-xacminh.online/login", "https://dichvucong.gov.vn"], inputs=uin)
            ubtn.click(lambda u: analyze_url(det, u), uin, uout)
    app.launch(inbrowser=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--backend", choices=["vncorenlp", "underthesea"], default="vncorenlp")
    args = ap.parse_args()
    det = Detector(args.backend)
    run_cli(det) if args.cli else run_web(det)


if __name__ == "__main__":
    main()
