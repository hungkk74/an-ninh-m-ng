# Thực nghiệm: phát hiện email phishing tiếng Việt (NB, LR, PhoBERT) và mở rộng URL

Mọi tham số nằm trong `config.py`. Mỗi bước ghi kết quả vào `outputs/`, bước 9 gộp lại thành
`outputs/results.json`, bước 10 điền số vào báo cáo Word.

## 1. Cài đặt (Windows, Python 3.10–3.12)

```bat
cd "D:\code an ninh mạng"
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python check_env.py
```

- `torch` cài riêng, **trước** `requirements.txt`:
  - máy có GPU NVIDIA (RTX 50 series cần CUDA 12.8 trở lên): `pip install torch --index-url https://download.pytorch.org/whl/cu128`
  - máy chỉ có CPU: `pip install torch`
- PhoBERT và mô hình dịch của VinAI là repo "gated" trên Hugging Face: cần tài khoản, bấm đồng ý điều khoản
  trên trang https://huggingface.co/vinai/phobert-base-v2 và https://huggingface.co/vinai/vinai-translate-en2vi-v2,
  tạo token (Settings → Access Tokens, quyền Read) rồi chạy
  `python -c "from huggingface_hub import login; login()"` và dán token vào.
- Kiểm tra máy: `python check_env.py` (GPU, tách từ, mô hình dịch, train thử PhoBERT).
- Tách từ bằng VnCoreNLP cần **Java 8 trở lên** (`java -version`). Không có Java thì dùng
  `--backend underthesea` ở bước 3 và bước 8, và ghi rõ điều đó trong báo cáo.

## 2. Đặt dữ liệu

| Thư mục | Nội dung |
|---|---|
| `data/raw/kaggle/` | Các file CSV của Kaggle "Phishing Email Dataset" (Nazario.csv, Nigerian_Fraud.csv, Enron.csv, SpamAssasin.csv, …) |
| `data/raw/phishvn/` | Giải nén PhishVN (Mendeley, DOI 10.17632/b97hxbxtpd) vào đây, giữ nguyên thư mục con |
| `data/raw/ood/sms_vi.csv` | (Không bắt buộc, hiện chưa có) Spam SMS tiếng Việt, 2 cột `text,label` (1 = spam, 0 = hợp lệ) |
| `data/raw/ood/manual_vi.csv` | 120 mẫu tiếng Việt (60 phishing, 60 hợp lệ) do Claude (AI) soạn, cột `text,label` |

Chạy `python 00_inspect_data.py` để xem tên file, tên cột và phân bố nhãn. Nếu tên file khác
`PHISH_SOURCES` / `LEGIT_SOURCES` trong `config.py` thì sửa ở đó.

## 3. Các bước

| Bước | Lệnh | Máy chạy được | Dùng cho báo cáo |
|---|---|---|---|
| 0 | `python 00_inspect_data.py` | laptop | kiểm tra dữ liệu |
| 1 | `python 01_prepare_data.py` | laptop | Bảng 3.1 (`data.*`) |
| 2 | `python 02_translate.py --limit 50` rồi `python 02_translate.py` | **nên dùng GPU** | cột `text_vi`, file chấm dịch |
| 3 | `python 03_segment.py` | laptop | `data.len_mean`, `data.len_median` |
| 4 | `python 04_baselines.py --lang vi` và `python 04_baselines.py --lang en` | laptop | Bảng 3.2, 3.4, 3.6, 3.11 |
| 5 | `python run_phobert_all.py` (thêm `--lc` nếu muốn PhoBERT trên Hình 3.7) | **cần GPU** | Bảng 3.4, 3.5, Hình 3.3 |
| 7 | `python 07_url_model.py` | laptop | Bảng 3.8, 3.9 |
| 8 | `python 08_ood_eval.py` | laptop (PhoBERT suy luận chậm nhưng chạy được) | Bảng 3.7 |
| 9 | `python 09_analyze.py` | laptop | McNemar, bootstrap, Hình 3.3–3.7, `errors.csv` |
| 10 | `python 10_fill_report.py "D:\...\An_ninh_mạng.docx"` | laptop | tạo `..._filled.docx` |

Bước 2 và 5 dừng giữa chừng vẫn chạy tiếp được: bản dịch được lưu dần, lần huấn luyện nào đã
xong thì bỏ qua.

### Việc nhóm làm tay giữa các bước
- Sau bước 2: mở `data/processed/translation_check.csv` (100 cặp Anh–Việt), điền cột `ok`
  1 (dịch đạt) hoặc 0. Bước 9 tính `translation.good_rate`.
- Sau bước 9: mở `outputs/errors.csv`, điền cột `nguyen_nhan` để làm Bảng 3.10 và 3.13.
- Bảng 3.11 lấy từ `outputs/top_terms.csv`; Bảng 3.12 chọn tay vài cặp từ `translation_check.csv`.

## 4. Laptop không có GPU rời (Ryzen 7 H255)

- Bước 0, 1, 3, 4, 7, 8, 9, 10 chạy tốt trên CPU (vài phút đến vài chục phút).
- **Dịch (bước 2)** và **huấn luyện PhoBERT (bước 5)** trên CPU rất chậm. Cả hai script in ra
  thời gian ước tính ngay sau vài lô đầu, nên hãy chạy thử để biết con số thật trên máy bạn.
  Ước lượng thô: PhoBERT-base với 7.000 email huấn luyện mất cỡ một giờ mỗi epoch trên CPU,
  mà toàn bộ thực nghiệm cần khoảng 8 lần huấn luyện x 4 epoch.
- Cách khuyên dùng: chạy bước 2 và 5 trên máy có GPU NVIDIA (máy bàn RTX 5070 Ti nếu còn dùng
  được, hoặc Kaggle Notebook có GPU miễn phí theo hạn mức tuần), rồi chép `outputs/` và
  `models/phobert_base_s42/` về laptop để chạy tiếp các bước còn lại.
  - Kaggle: tải thư mục dự án lên thành một Dataset, tạo Notebook bật GPU, chép thư mục sang
    `/kaggle/working`, `pip install -r requirements.txt`, rồi chạy `python 02_translate.py`
    và `python run_phobert_all.py`; tải về `data/processed/`, `outputs/` và `models/phobert_base_s42/`.
- Nếu bắt buộc chạy toàn bộ trên CPU: giảm `N_PER_CLASS` (ví dụ 2000) và `EPOCHS` (ví dụ 3) trong
  `config.py`, chạy `python run_phobert_all.py --only base` trước. Ghi các giá trị đã dùng vào
  Bảng 3.1 và 3.3 của báo cáo.

## 5. Ghi chú khi viết báo cáo

- NB và LR tất định (không phụ thuộc seed), nên độ lệch chuẩn của chúng bằng 0. Nên ghi một câu
  dưới Bảng 3.4 để người đọc hiểu vì sao "± 0".
- Nhãn kịch bản của PhishVN chỉ gắn cho URL phishing, nên F1 theo từng kịch bản không có nghĩa.
  `07_url_model.py` tính **tỷ lệ phát hiện (recall)** theo kịch bản. Trong Bảng 3.9 hãy đổi tiêu đề
  cột "F1" thành "Recall" và các chỗ `{{url.scenario.X.f1}}` thành `{{url.scenario.X.recall}}`.
- Đối chứng PhoBERT mặc định chạy một seed (42); muốn chạy đủ 3 seed thì thêm `--ablation_all_seeds`.
- `results.json` có thêm vài khóa hữu ích chưa có chỗ trong báo cáo: `phobert.gpu`,
  `stat.mcnemar_b`, `stat.mcnemar_c`, `ood.*.f1_ci_low/high`, `data.segmenter`, `nb.params`, `lr.params`.
- Mô hình dịch `vinai/vinai-translate-en2vi-v2` có giấy phép AGPL-3.0; PhoBERT là `vinai/phobert-base-v2`.

## 6. Demo

Sau khi đã chạy bước 4, 5 (`run_phobert_all.py`) và 7:
```bat
python demo.py          # mở giao diện web trên trình duyệt (http://127.0.0.1:7860)
python demo.py --cli    # chế độ dòng lệnh
```
- Tab **Email**: dán nội dung email tiếng Việt; hiện xác suất phishing của NB, LR, PhoBERT và
  kiểm tra luôn các URL có trong email bằng mô hình URL.
- Tab **URL**: nhập một URL bất kỳ; 21 đặc trưng được tính bằng `url_features.py`
  (đã đối chiếu khớp với `vn_compphish.csv` trên >= 99,9% URL).
