"""Bước 10: điền số liệu từ outputs/results.json vào các chỗ {{khóa}} trong báo cáo Word.
  python 10_fill_report.py "D:/.../An_ninh_mạng.docx"
Tạo file mới <tên>_filled.docx, không sửa file gốc. Định dạng chữ quanh chỗ điền được giữ nguyên.
Các khóa chưa có số liệu được giữ lại và liệt kê ở cuối."""
import json
import math
import re
import sys
from pathlib import Path

from docx import Document

import config as C

PH = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def num(x, d):
    s = f"{x:,.{d}f}"
    if C.DECIMAL_COMMA:
        s = s.replace(",", "§").replace(".", ",").replace("§", ".")
    return s


def fmt(key, v):
    if v is None:
        return None
    if isinstance(v, str):
        return v
    if isinstance(v, bool):
        return "có" if v else "không"
    if isinstance(v, int) or (isinstance(v, float) and v.is_integer() and not key.endswith(("_std", "_mean", ".f1"))
                              and abs(v) >= 2):
        return num(v, 0)
    if key.endswith("_p"):
        if v < 1e-4:
            e = math.floor(math.log10(v))
            return f"{num(v / 10 ** e, 1)} × 10{str(e).translate(SUP)}"
        return num(v, 4)
    if key.endswith("train_min"):
        return num(v, 1) if v >= 1 else num(v, 3 if v >= 0.01 else 4)
    if key.startswith("data.len"):
        return num(v, 1)
    if key.endswith("infer_ms"):
        return num(v, 2)
    return num(v, C.DECIMALS)


def fill_paragraph(p, vals, missing):
    while True:
        runs = p.runs
        text = "".join(r.text for r in runs)
        todo = [m for m in PH.finditer(text) if fmt(m.group(1), vals.get(m.group(1))) is not None]
        for m in PH.finditer(text):
            if vals.get(m.group(1)) is None:
                missing.add(m.group(1))
        if not todo:
            return
        m = todo[-1]  # thay từ cuối lên để vị trí phía trước không đổi
        value = fmt(m.group(1), vals[m.group(1)])
        pos, spans = 0, []
        for r in runs:
            spans.append((pos, pos + len(r.text)))
            pos += len(r.text)
        si = next(i for i, (a, b) in enumerate(spans) if a <= m.start() < b)
        ei = next(i for i, (a, b) in enumerate(spans) if a < m.end() <= b)
        if si == ei:
            r = runs[si]
            off = spans[si][0]
            r.text = r.text[:m.start() - off] + value + r.text[m.end() - off:]
        else:
            runs[si].text = runs[si].text[:m.start() - spans[si][0]] + value
            for k in range(si + 1, ei):
                runs[k].text = ""
            runs[ei].text = runs[ei].text[m.end() - spans[ei][0]:]


def all_paragraphs(doc):
    def walk(container):
        for p in container.paragraphs:
            yield p
        for t in container.tables:
            for row in t.rows:
                for cell in row.cells:
                    yield from walk(cell)
    yield from walk(doc)
    for s in doc.sections:
        for part in (s.header, s.footer):
            yield from walk(part)


def main():
    if len(sys.argv) < 2:
        raise SystemExit('Cách dùng: python 10_fill_report.py "đường/dẫn/báo_cáo.docx"')
    src = Path(sys.argv[1])
    vals = json.loads((C.OUT / "results.json").read_text(encoding="utf-8"))
    doc = Document(src)
    missing = set()
    for p in all_paragraphs(doc):
        if "{{" in p.text:
            fill_paragraph(p, vals, missing)
    dst = src.with_name(src.stem + "_filled.docx")
    doc.save(dst)
    print(f"Đã ghi {dst}")
    if missing:
        print(f"Còn {len(missing)} khóa chưa có số liệu:")
        for k in sorted(missing):
            print("  ", k)


if __name__ == "__main__":
    main()
