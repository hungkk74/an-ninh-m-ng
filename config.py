"""Cấu hình chung cho toàn bộ thực nghiệm. Sửa ở đây, không sửa trong từng script."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
KAGGLE_DIR = RAW / "kaggle"      # các file CSV của Kaggle "Phishing Email Dataset"
PHISHVN_DIR = RAW / "phishvn"    # giải nén PhishVN (Mendeley) vào đây
OOD_DIR = RAW / "ood"            # sms_vi.csv, manual_vi.csv (cột text,label)
PROC = DATA / "processed"
OUT = ROOT / "outputs"
RES = OUT / "results"            # mỗi script ghi một file json phần kết quả
PRED = OUT / "preds"             # xác suất dự đoán trên tập kiểm tra
FIG = OUT / "figures"
MODELS = ROOT / "models"

# ---- Nguồn email (tên file trong KAGGLE_DIR, không phân biệt hoa thường) ----
# Phishing lấy các dòng label=1, hợp lệ lấy các dòng label=0 của các file tương ứng.
PHISH_SOURCES = ["Nazario.csv", "Nigerian_Fraud.csv"]
LEGIT_SOURCES = ["Enron.csv", "SpamAssasin.csv"]

N_PER_CLASS = 5000        # số email tối đa mỗi lớp sau khi loại trùng (giảm nếu dịch quá lâu)
MAX_CHARS = 2000          # cắt thân thư tiếng Anh trước khi dịch (dịch là bước tốn thời gian nhất)
SPLIT = (0.70, 0.15, 0.15)
SPLIT_SEED = 42

# ---- Dịch máy ----
MT_MODEL = "vinai/vinai-translate-en2vi-v2"   # mBART, giấy phép AGPL-3.0
MT_MAX_TOKENS = 200       # độ dài mỗi đoạn đưa vào mô hình dịch
MT_BATCH = 16             # giảm xuống 4-8 nếu hết bộ nhớ
MT_BEAMS = 1              # 1 = greedy (nhanh); 4-5 cho chất lượng tốt hơn nhưng chậm hơn nhiều

# ---- PhoBERT ----
PHOBERT = "vinai/phobert-base-v2"
SEEDS = [42, 43, 44]
MAX_LEN = 256
BATCH = 16
LR = 2e-5
EPOCHS = 4
PATIENCE = 2
WARMUP = 0.1
WEIGHT_DECAY = 0.01

# ---- Thống kê ----
N_BOOT = 1000

# Định dạng số khi điền vào báo cáo: dấu phẩy thập phân kiểu Việt Nam
DECIMALS = 4
DECIMAL_COMMA = True

for p in (PROC, RES, PRED, FIG, MODELS, KAGGLE_DIR, PHISHVN_DIR, OOD_DIR):
    p.mkdir(parents=True, exist_ok=True)
