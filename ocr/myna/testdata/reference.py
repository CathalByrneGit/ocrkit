"""Writes the reference fixtures from myna-ocr 1.0.0 (Apache-2.0) itself.

    python reference.py ops            > detect_ops.json   (no model; also writes columns.png)
    python reference.py pages MODELS page.png... > detect_pages.json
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
    print(json.dumps(ops() if sys.argv[1] == "ops" else pages(sys.argv[2], sys.argv[3:]), separators=(",", ":")))
