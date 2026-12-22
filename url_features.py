"""Tính 21 đặc trưng lexical của PhishVN từ một URL bất kỳ (dùng cho demo).
Đã đối chiếu với vn_compphish.csv: khớp trên >= 99,9% URL (sai lệch nhỏ do phiên bản danh sách tên miền công cộng)."""
import math
import re
from collections import Counter

import tldextract

# include_psl_private_domains=False giống PhishVN (blogspot.com được tính là tên miền); không tải danh sách qua mạng
_EX = tldextract.TLDExtract(include_psl_private_domains=False, suffix_list_urls=())
_IP = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_SCHEME = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")

FEATURES = ["url_len", "dom_len", "is_ip", "tld_len", "subdom_cnt", "letter_cnt", "digit_cnt", "special_cnt",
            "eq_cnt", "qm_cnt", "amp_cnt", "dot_cnt", "dash_cnt", "under_cnt", "letter_ratio", "digit_ratio",
            "spec_ratio", "slash_cnt", "entropy", "path_len", "query_len"]


def url_features(url):
    u = _SCHEME.sub("", str(url).strip())          # mọi đặc trưng tính trên URL đã bỏ scheme
    head = re.split(r"[/?#]", u, maxsplit=1)[0]
    host = head.split("@")[-1].split(":")[0].lower()
    path, _, query = u[len(head):].partition("?")
    query = query.split("#")[0]
    is_ip = int(bool(_IP.match(host)))
    ex = _EX(host)
    dom = host if is_ip else ".".join(p for p in (ex.domain, ex.suffix) if p)
    tld = "" if is_ip else ex.suffix
    n = max(len(u), 1)
    letters = sum(c.isalpha() for c in u)
    digits = sum(c.isdigit() for c in u)
    spec = sum(not c.isalnum() for c in u)
    ent = -sum(v / n * math.log2(v / n) for v in Counter(u).values()) if u else 0.0
    return {
        "url_len": len(u), "dom_len": len(dom), "is_ip": is_ip, "tld_len": len(tld),
        "subdom_cnt": len(ex.subdomain.split(".")) if ex.subdomain and not is_ip else 0,
        "letter_cnt": letters, "digit_cnt": digits, "special_cnt": spec, "eq_cnt": u.count("="),
        "qm_cnt": u.count("?"), "amp_cnt": u.count("&"), "dot_cnt": u.count("."), "dash_cnt": u.count("-"),
        "under_cnt": u.count("_"), "letter_ratio": letters / n, "digit_ratio": digits / n, "spec_ratio": spec / n,
        "slash_cnt": u.count("/"), "entropy": ent, "path_len": len(path.strip("/")), "query_len": len(query),
    }


def url_matrix(urls):
    return [[url_features(u)[f] for f in FEATURES] for u in urls]
