"""Ghép dòng OCR thành hàng và tách trường theo mẫu in:

    NSX:DDMMYY HH:MM
    HSD:DDMMYY LLL        (LLL = mã lô 3 chữ số, vd 721)
"""
import re
from dataclasses import dataclass
from datetime import date

import numpy as np

# Ký tự hay bị đọc nhầm trên font chấm (dot-matrix) trong vùng chữ số; ';' '.' -> ':'
_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1",
                            "i": "1", "Z": "2", "z": "2", "S": "5", "s": "5", "B": "8", "G": "6",
                            "b": "6", "T": "7", "g": "9", "q": "9", "A": "4", ";": ":", ".": ":"})

# Nhãn: chịu nhầm N->W/M, S->5/$, X->K, D->0/O
_LABEL = {
    "NSX": re.compile(r"[NWM]\s*[S5$]\s*[XK]", re.I),
    "HSD": re.compile(r"H\s*[S5$]\s*[D0O]|\bHD\b", re.I),
}
# ':' sau nhãn hay bị đọc thành '1' hoặc mất -> [:1]?. ':' giữa giờ BẮT BUỘC (đọc ra ':' hoặc '1'):
# trên hàng đạt nó luôn đọc được; khi vết che rơi vào "0:" OCR có thể bịa "2002" -> phải loại.
_FULL = {
    "NSX": re.compile(r"^[:1]?(\d{6})(\d{2})[:1](\d{2})$"),
    "HSD": re.compile(r"^[:1]?(\d{6})(\d{3})$"),
}
_DATE_ONLY = re.compile(r"[:1]?(\d{6})")


@dataclass
class Field:
    label: str
    raw: str
    digits: str | None      # DDMMYY
    extra: str | None       # NSX: "HH:MM"; HSD: mã lô
    conf: float

    def to_date(self, fmt="DMY"):
        if not self.digits:
            return None
        a, b, c = int(self.digits[:2]), int(self.digits[2:4]), int(self.digits[4:])
        d, m, y = (a, b, c) if fmt == "DMY" else (c, b, a)
        try:
            return date(2000 + y, m, d)
        except ValueError:
            return None


def group_rows(lines):
    """lines: list[(text, conf, poly, flipped)] -> list[(row_text, min_conf)].

    Gom theo tâm y thành hàng; trong hàng sắp theo x (ngược lại nếu đa số dòng đã bị lật 180°)."""
    if not lines:
        return []
    items = []
    for t, c, p, fl in lines:
        p = np.asarray(p, np.float32).reshape(-1, 2)
        items.append((p[:, 1].mean(), p[:, 0].mean(), np.ptp(p[:, 1]), t, c, fl))
    items.sort(key=lambda x: x[0])
    hmed = float(np.median([max(it[2], 1) for it in items]))
    rows, cur = [], [items[0]]
    for it in items[1:]:
        if abs(it[0] - np.mean([x[0] for x in cur])) < 0.6 * hmed:
            cur.append(it)
        else:
            rows.append(cur)
            cur = [it]
    rows.append(cur)
    out = []
    for r in rows:
        flipped = sum(x[5] for x in r) * 2 > len(r)
        r.sort(key=lambda x: x[1], reverse=flipped)
        out.append((" ".join(x[3] for x in r), min(x[4] for x in r)))
    return out


def parse_row(text, conf):
    """-> list[Field] cho các nhãn tìm thấy trong hàng."""
    found = []
    for label, pat in _LABEL.items():
        m = pat.search(text)
        if not m:
            continue
        rest = text[m.end():].translate(_DIGIT_FIX)
        compact = re.sub(r"[^0-9:]", "", rest)
        digits = extra = None
        f = _FULL[label].match(compact)
        if f:
            digits = f.group(1)
            extra = f"{f.group(2)}:{f.group(3)}" if label == "NSX" else f.group(2)
            if label == "NSX" and not (int(f.group(2)) < 24 and int(f.group(3)) < 60):
                extra = None
        else:
            # ngày đủ 6 số (một cụm liền) nhưng phần sau (giờ/mã lô) thiếu hoặc sai
            s = re.sub(r"[^0-9: ]", "", rest).strip().lstrip(":").strip()
            first = s.split()[0] if s else ""
            d = _DATE_ONLY.fullmatch(first)
            if d:
                digits = d.group(1)
        found.append(Field(label, text, digits, extra, conf))
    return found


def parse_lines(lines):
    """lines: list[(text, conf, poly, flipped)] -> dict label -> Field (field đầy đủ nhất, conf cao nhất)."""
    out = {}
    for text, conf in group_rows(lines):
        for f in parse_row(text, conf):
            old = out.get(f.label)
            rank = (bool(f.digits), bool(f.extra), f.conf)
            if old is None or rank > (bool(old.digits), bool(old.extra), old.conf):
                out[f.label] = f
    return out
