"""Writes the reference fixtures from myna-ocr 1.0.0 (Apache-2.0) itself.

    python reference.py ops            > detect_ops.json   (no model; also writes columns.png)
    python reference.py pages MODELS page.png... > detect_pages.json
    python reference.py crops          > crop_ops.json     (no model; also writes strips.png)
    python reference.py recognize MODELS page.png... > read_pages.json
"""
import json
import sys

import numpy as np

from myna_ocr import detect as d


def lines_json(lines):
    return [{"centre": np.asarray(c, float).round(4).tolist(), "h": float(h), "score": float(s)} for c, h, s in lines]


def page_lines(lines):
    return [{"centre": np.asarray(l.centre, float).round(3).tolist(), "h": float(l.H), "score": float(l.score),
             "box": np.asarray(l.box, float).round(3).tolist()} for l in lines]


def logits(rng, h, w):
    """A detector output with line-like blobs: (logit, centre offset, log height)."""
    out = np.zeros((3, h, w), np.float32)
    out[0] = rng.normal(-4.0, 1.0, (h, w))
    out[1] = rng.normal(0.0, 0.15, (h, w))
    out[2] = np.log(12.0) + rng.normal(0.0, 0.2, (h, w))
    for y in range(3, h - 3, 7):
        x = int(rng.integers(0, 6))
        while x < w - 6:
            n = int(rng.integers(3, 30))
            out[0, y:y + int(rng.integers(1, 4)), x:x + n] = rng.normal(1.0, 1.5)
            x += n + int(rng.integers(1, 9))
    return np.round(out, 3)


def page(rng):
    """A two-column page of block 'words', and detected lines that run across its gutter."""
    g = np.full((600, 900), 245, np.uint8)
    lines = []
    H = 14.0
    for row in range(24):
        y = 30 + 22 * row
        spans = [(40, 420), (470, 860)]
        for a, b in spans:
            x = a
            while x < b - 8:
                n = int(rng.integers(12, 46))
                g[y - 4:y + 4, x:min(x + n, b)] = 20
                x += n + int(rng.integers(3, 6))
            g[y - 4:y + 4, b - 6:b] = 20
        if row % 5 == 2:  # a line the detector joined across the columns
            lines.append((40.0, 860.0, float(y), H))
        elif row == 11:   # a heading with ink across the gutter
            g[y - 4:y + 4, 40:860] = 20
            lines.append((40.0, 860.0, float(y), H))
        else:
            lines += [(40.0, 420.0, float(y), H), (470.0, 860.0, float(y), H)]
    return g, lines


def as_lines(spans):
    out = []
    for x0, x1, y, H in spans:
        c = np.array([[x0, y], [(x0 + x1) / 2, y], [x1, y]], np.float32)
        out.append(d.Line(c, H, 0.9, d.line_box(c, H)))
    return out


def sha(a):
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def crops():
    """Line strips, ink maps and crops of a noisy page, and label reordering."""
    import cv2
    from myna_ocr import crop as C, labels as L
    rng = np.random.default_rng(3)
    g = cv2.GaussianBlur(rng.integers(0, 256, (120, 200)).astype(np.uint8), (5, 5), 1.0)
    g[60:, :] = 255 - (g[60:, :] // 3)   # light paper below
    g[:60, :] = g[:60, :] // 3           # dark ground above, with light type
    g[20:30, 20:150] = 230
    cv2.imwrite("strips.png", g)
    cases = []
    for centre, H in (([[10.0, 25.0], [90.5, 27.25], [180.0, 22.0]], 14.3), ([[-4.0, 90.0], [60.0, 92.0]], 30.0),
                      ([[100.0, 100.0], [205.0, 118.0]], 9.0), ([[30.0, 75.0]], 1.0), ([[0.0, 60.0], [199.0, 60.0]], 90.0)):
        c = np.array(centre, np.float32)
        st = C.straighten(g, c, H)
        ink = C.ink_map(st)
        (out, x0, sx) = C.crop_line_geo(g, c, H)
        hi = C.resize(ink, 48)
        cases.append({"centre": centre, "h": H, "rows": st.shape[0], "cols": st.shape[1], "strip": sha(st),
                      "ink": sha(ink), "width": out.shape[1], "x0": x0, "sx": sx,
                      "crop": [round(float(v), 6) for v in out.ravel()[::7]],
                      "hi_width": hi.shape[1], "hi": [round(float(v), 6) for v in hi.ravel()[::7]]})
    texts = ["abc def", "םולש 2015 םלוע", "السعر: 45 ريال", "ກໍາ ນ້ໍາ", "한글 abc", "ិក េខ", "িক োক", "(אב) x", "OK עברית fin", "ေကျ"]
    labels = []
    for t in texts:
        seq = list(L.to_classes(t)) if any(0xAC00 <= ord(ch) <= 0xD7A3 for ch in t) else list(t)
        xs = [float(i) * 3 + 1 for i in range(len(seq))]
        vis, vxs = L.to_logical(seq, xs)
        text, pos = L.from_classes_aligned(vis, vxs)
        labels.append({"in": seq, "text": text, "xs": [round(float(x), 4) for x in pos]})
    return {"crops": cases, "labels": labels}


def recognize(models, paths):
    """The L recognizer (without its lexicon) on each page's refined lines."""
    import cv2
    from myna_ocr import crop as C
    from myna_ocr.recognize import Recognizer
    from myna_ocr.refine import Refiner
    det = d.Detector(models + "/det.onnx", 1)
    ref = Refiner(models + "/refine.onnx", 1)
    rec = Recognizer(models + "/rec.onnx", models + "/meta.json", 1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        lines = det(g)[:40]
        cH = ref(g, [(ln.centre, ln.H) for ln in lines])
        geo = [C.crop_line_geo(g, c, H) for c, H in cH]
        reads = rec([x[0] for x in geo])
        res.append({"page": p.split("/testdata/")[-1], "lines": [
            {"centre": np.asarray(ln.centre, float).tolist(), "h": float(ln.H), "rh": float(H),
             "ry": float(np.asarray(c)[0, 1]), "width": x[0].shape[1], "text": r[0], "conf": float(r[1]),
             "xs": [round(float(v), 2) for v in r[2]]} for ln, (c, H), x, r in zip(lines, cH, geo, reads)]})
    return res


def ops():
    import cv2
    rng = np.random.default_rng(1)
    import hashlib
    res = {"decode": [], "splits": [], "resize": []}
    for h, w in ((48, 64), (64, 48)):
        out = logits(rng, h, w)
        res["decode"].append({"h": h, "w": w, "out": [float(v) for v in out.ravel()],
                              "raw": lines_json(d.decode(out, join=False)), "joined": lines_json(d.decode(out))})
    g, spans = page(rng)
    noise = np.random.default_rng(2).integers(0, 256, (61, 97), np.uint8)
    cv2.imwrite("noise.png", noise)
    for w, h in ((150, 90), (97, 61), (40, 23), (48, 61), (194, 122), (101, 200)):
        interp = cv2.INTER_AREA if w < 97 else cv2.INTER_LINEAR
        out = cv2.resize(noise, (w, h), interpolation=interp)
        res["resize"].append({"w": w, "h": h, "sha": hashlib.sha256(out.tobytes()).hexdigest()})
    d.CHAN_MINLINES = 4
    lines = as_lines(spans)
    cv2.imwrite("columns.png", g)
    res["splits"].append({"page": "columns.png", "lines": page_lines(lines),
                          "gutters": page_lines(d.split_gutters(g, lines)),
                          "aligned": page_lines(d.split_aligned(g, lines)),
                          "channels": page_lines(d.split_channels(g, lines))})
    return res


def pages(models, paths):
    import cv2
    det = d.Detector(models + "/det.onnx", 1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        lines = [{k: v for k, v in l.items() if k != "centre"} for l in page_lines(det(g))]
        res.append({"page": p.split("/testdata/")[-1], "lines": lines})
    return res


if __name__ == "__main__":
    what = sys.argv[1]
    out = ops() if what == "ops" else crops() if what == "crops" else \
        {"pages": pages, "recognize": recognize}[what](sys.argv[2], sys.argv[3:])
    print(json.dumps(out, separators=(",", ":")))
