"""Bước 0: xem các file dữ liệu đã tải về có những cột nào và phân bố nhãn ra sao.
Chạy bước này trước để chắc tên file/cột khớp với config.py."""
import config as C
from common import read_csv_any

for folder in (C.KAGGLE_DIR, C.PHISHVN_DIR, C.OOD_DIR):
    files = sorted(folder.rglob("*.csv"))
    print(f"\n=== {folder} ({len(files)} file CSV)")
    for f in files:
        try:
            df = read_csv_any(f)
        except Exception as e:  # noqa: BLE001
            print(f"  {f.name}: lỗi đọc ({e})")
            continue
        print(f"  {f.relative_to(folder)}: {len(df)} dòng; cột = {list(df.columns)}")
        for lab in ("label", "Label", "is_phishing", "class", "target"):
            if lab in df.columns:
                print(f"     {lab}: {df[lab].value_counts(dropna=False).to_dict()}")
                break
