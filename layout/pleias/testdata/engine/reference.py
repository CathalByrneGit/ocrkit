"""Reference fixtures for the Pleias engine port, made with Pleias-OCR's own Python.

Run by hand (needs onnxruntime, opencv-python-headless, numpy, pillow):

    python3 -I reference.py --src DIR --out DIR

--src is a checkout of PleIAs/Pleias-OCR at the pinned revision (the
directory holding pleias_ocr/, onnx/ and samples/). The script writes each
fixture page as a grayscale PNG decoded by OpenCV, so Go and Python read the
same pixels, and beside it a JSON record of what each stage of
PleiasOCR.predict_image took and returned. It also writes cv2ops.json: small
inputs and OpenCV's outputs for the image operations the Go port copies.
"""
import argparse
import base64
import copy
import hashlib
import json
import os
import sys
import types

import cv2
import numpy as np
from PIL import Image, ImageDraw


def load_pleias(src):
    # Register the packages without running pleias_ocr/__init__.py, which
    # imports the sheet-music runtime.
    for name, sub in (("pleias_ocr", "pleias_ocr"), ("pleias_ocr._vendor", "pleias_ocr/_vendor")):
        m = types.ModuleType(name)
        m.__path__ = [os.path.join(src, sub)]
        sys.modules[name] = m
    import pleias_ocr.engine as E
    import pleias_ocr.det as D
    return E, D


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return round(float(v), 6)
    return v


class Recorder:
    def __init__(self, E, ocr):
        self.rec = {}
        rec = self.rec

        def wrap_mod(name):
            f = getattr(E, name)

            def g(*a, **k):
                out = f(*a, **k)
                rec[name] = out
                return out
            setattr(E, name, g)

        for n in ("orient_page", "line_flip_vote", "detect_page"):
            wrap_mod(n)

        route = ocr.router.route

        def route_w(gray, boxes, *a, **k):
            out = route(gray, boxes, *a, **k)
            rec["route_in"] = [list(map(float, b)) for b in boxes]
            rec["route"] = out
            return out
        ocr.router.route = route_w

        read = ocr.recognizer.read_page

        def read_w(img, boxes, *a, **k):
            out = read(img, boxes, *a, **k)
            rec["read_in"] = [list(map(float, b)) for b in boxes]
            rec["read"] = out
            return out
        ocr.recognizer.read_page = read_w

        asm = ocr.layout.assemble_page

        def asm_w(img, lines, regs, *a, **k):
            rec["lines"] = copy.deepcopy(lines)
            rec["regs"] = copy.deepcopy(regs)
            return asm(img, lines, regs, *a, **k)
        ocr.layout.assemble_page = asm_w

        maths = ocr.math_reader.apply

        def maths_w(img, lines):
            rec["math_in"] = copy.deepcopy(lines)
            n = maths(img, lines)
            rec["math_n"] = n
            rec["math_out"] = copy.deepcopy(lines)
            return n
        ocr.math_reader.apply = maths_w

        ln = ocr.linenet.detect_and_crop

        def ln_w(img, long_side):
            boxes, poly = ln(img, long_side)
            rec["linenet"] = (boxes, poly)
            return boxes, poly
        ocr.linenet.detect_and_crop = ln_w


def fixture(E, D, ocr, r, gray, handwriting="auto"):
    r.rec.clear()
    res = ocr.predict_image(gray, handwriting=handwriting)
    doc = res["json"]
    rc = r.rec
    out = {"gray": hashlib.sha256(np.ascontiguousarray(D.normalize_dark_microfilm(gray)).tobytes()).hexdigest()}
    rot_k = doc["page"].get("rotation", 0) // 90
    o2 = doc["page"].get("orient2")
    out["orient"] = dict(o2, rot_k=rot_k) if o2 else None
    if "detect_page" in rc:
        boxes, qmap, regs = rc["detect_page"]
        out["det"] = {
            "boxes": boxes,
            "quads": [qmap.get(tuple(np.round(b, 1))) for b in boxes],
            "regs": regs,
        }
    if "route" in rc:
        ps, pm, ph, dhm, nt = rc["route"]
        out["route_in"] = rc["route_in"]
        out["route"] = {"p_script4": ps, "p_math": pm, "p_hand": ph, "doc_hm": dhm, "nt_mask": nt}
    if "read" in rc:
        reads, embs, ndrop = rc["read"]
        out["read_in"] = rc["read_in"]
        out["reads"] = [{"i": i, "text": t, "hw": hw, "conf": c,
                         "emb8": (embs[i][:8] if embs.get(i) is not None else None)}
                        for i, (t, hw, c) in sorted(reads.items())]
        out["crop_dropped"] = ndrop
    if "lines" in rc:
        out["lines"] = rc["lines"]
        out["regs"] = rc["regs"]
    if "math_in" in rc:
        keys = ("bbox", "quad", "text", "hw", "rconf", "pm", "r5", "src", "fl_draft", "fl_acc_z")
        out["math_in"] = [{k: l[k] for k in keys if k in l} for l in rc["math_in"]]
        out["math_out"] = [{k: l[k] for k in keys if k in l} for l in rc["math_out"]]
        out["math_n"] = rc["math_n"]
    if "linenet" in rc:
        boxes, poly = rc["linenet"]
        out["linenet"] = {"boxes": boxes or [], "crops": [
            {"i": i, "w": int(c.shape[1]), "sum": int(c.sum(dtype=np.int64)), "sha": hashlib.sha256(c.tobytes()).hexdigest()}
            for i, c in sorted(poly.items())]}
    out["doc"] = doc
    out["markdown"] = res["markdown"]
    return clean(out), res


def b64(a):
    return {"shape": list(a.shape), "data": base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()}


def cv2ops():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    stripes = np.tile(np.array([0, 255, 128, 30, 200], np.uint8), (29, 9))[:, :41]
    cases = []
    for src, name in ((img, "random"), (stripes, "stripes")):
        h, w = src.shape
        for f in (2.0, 2.5, 3.0, 1 / 1.7):
            nw, nh = max(1, int(w / f)), max(1, int(h / f))
            cases.append({"op": "resize_area", "name": f"{name}/{f:.3f}", "in": b64(src), "w": nw, "h": nh,
                          "out": b64(cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA))})
        for f in (1.6, 1 / 1.3):
            nw, nh = max(1, int(w * f)), max(1, int(h * f))
            cases.append({"op": "resize_linear", "name": f"{name}/{f:.3f}", "in": b64(src), "w": nw, "h": nh,
                          "out": b64(cv2.resize(src, (nw, nh), interpolation=cv2.INTER_LINEAR))})
    big = rng.integers(0, 256, (90, 120), dtype=np.uint8)
    q = np.array([[10.3, 20.7], [100.2, 12.1], [104.9, 50.4], [14.6, 58.8]], np.float32)
    W, H = 160, 64
    M = cv2.getPerspectiveTransform(q, np.array([[0, 0], [W, 0], [W, H], [0, H]], np.float32))
    cases.append({"op": "warp", "in": b64(big), "src": q.tolist(), "w": W, "h": H, "m": M.tolist(),
                  "out": b64(cv2.warpPerspective(big, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))})
    M2 = cv2.getPerspectiveTransform(q, np.array([[0, 0], [40, 0], [40, 16], [0, 16]], np.float32))
    cases.append({"op": "warp", "in": b64(big), "src": q.tolist(), "w": 40, "h": 16, "m": M2.tolist(),
                  "out": b64(cv2.warpPerspective(big, M2, (40, 16), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE))})
    bin_ = (rng.random((30, 40)) > 0.55).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(bin_, connectivity=8)
    cases.append({"op": "components", "in": b64(bin_), "n": int(n), "labels": lab.astype(np.int32).ravel().tolist(),
                  "stats": st.tolist()})
    page = rng.integers(150, 256, (80, 90), dtype=np.uint8)
    page[30:34, 5:85] = 20
    page[10:70, 44:46] = 30
    for c in (12, 15):
        cases.append({"op": "adaptive_mean", "in": b64(page), "block": 31, "c": c,
                      "out": b64(cv2.adaptiveThreshold(page, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, c))})
    blobs = (rng.random((50, 60)) > 0.93).astype(np.uint8)
    cases.append({"op": "close_ellipse", "in": b64(blobs), "kw": 15, "kh": 15,
                  "out": b64(cv2.morphologyEx(blobs, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))))})
    cases.append({"op": "dilate_rect", "in": b64(blobs), "kw": 3, "kh": 5,
                  "out": b64(cv2.dilate(blobs, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 5))))})
    for qs in ((2, 50, 98), (5, 95), (0.5, 80)):
        cases.append({"op": "percentile", "in": b64(img), "q": list(qs), "out": [float(v) for v in np.percentile(img, qs)]})
    # stage 2: cubic enlargement, a warp onto white, PIL's polygon fill
    for src, name in ((img, "random"), (stripes, "stripes")):
        h, w = src.shape
        for f in (1.6, 2.7, 1.05):
            nw, nh = int(w * f), int(h * f)
            cases.append({"op": "resize_cubic", "name": f"{name}/{f}", "in": b64(src), "w": nw, "h": nh,
                          "out": b64(cv2.resize(src, (nw, nh), interpolation=cv2.INTER_CUBIC))})
    q2 = np.array([[-3.2, 4.1], [108.0, 1.5], [116.3, 60.2], [2.0, 66.9]], np.float32)
    for W, H in ((130, 70), (64, 24)):
        M = cv2.getPerspectiveTransform(q2, np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
        cases.append({"op": "warp_white", "in": b64(big), "src": q2.tolist(), "w": W, "h": H, "m": M.tolist(),
                      "out": b64(cv2.warpPerspective(big, M, (W, H), borderValue=255))})
    prng = np.random.default_rng(11)
    for _ in range(12):
        W, H = int(prng.integers(20, 200)), int(prng.integers(10, 60))
        xx = np.linspace(prng.uniform(-4, 4), W + prng.uniform(-4, 4), 24)
        mid = H / 2 + prng.uniform(-H / 4, H / 4) * np.sin(xx / W * 3) + prng.normal(0, 1, 24)
        half = prng.uniform(2, H / 2)
        poly = [(x, y - half) for x, y in zip(xx, mid)] + [(x, y + half) for x, y in zip(xx[::-1], mid[::-1])]
        mk = Image.new("L", (W, H), 0)
        ImageDraw.Draw(mk).polygon([(float(x), float(y)) for x, y in poly], fill=255)
        cases.append({"op": "polygon", "w": W, "h": H, "src": [[float(x), float(y)] for x, y in poly],
                      "out": b64((np.asarray(mk) > 0).astype(np.uint8))})
    return cases


def splice_cases(M1):
    pairs = [
        ("Énergie $E=mc^{2}$ étudiée", "Énergie E=mc2 étudiée"),
        ("la mati$\\grave{e}$re $x_{1}$ est donn\u00e9e", "la matière x₁ est donnée"),
        ("the bound $C_{1}<C_{3}$ for the error", "the bound C₁ < C₃ for the error"),
        ("oű $a$ est réel et $b$ aussi", "où a est réel et b aussi"),
        ("Soit $f$ continue sur un intervalle fermé", "Soit f continue sur un intervalle fermé"),
        ("$x$ completely different prose here", "né zzz qqq"),
        ("Théorème. Pour tout $n\\geq 1$, la suite est bornée.", "Théorème. Pour tout n ≥ 1, la suite est bornée."),
        ("Wir zeigen, da$\\beta$ die Loesung fuer alle $t$ gilt", "Wir zeigen, daß die Lösung für alle t gilt"),
    ]
    return [{"reading": r, "draft": d, "out": M1.splice_prose(r, d)} for r, d in pairs]


def dense_page(small):
    """Tiny print with column rules: the half-size Dutch page tiled 3 rows by
    4 columns, a 2 px black rule down each seam between columns. Detection
    takes its dense pass and cuts lines at the rules."""
    h, w = small.shape
    g = np.tile(small, (3, 4))
    for c in range(1, 4):
        g[:, c * w - 1:c * w + 1] = 0
    return np.ascontiguousarray(g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated fixture names to (re)write; default all")
    ap.add_argument("--extended", action="store_true",
                    help="--src holds Pleias-OCR-Extended: read the Korean and Arabic pages as handwriting")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    want = lambda n: not only or n in only
    E, D = load_pleias(a.src)
    ocr = E.PleiasOCR(os.path.join(a.src, "onnx"), threads=1)
    r = Recorder(E, ocr)
    if a.extended:
        for name in ("korean", "arabic"):
            g = cv2.imread(os.path.join(a.out, name + ".png"), cv2.IMREAD_GRAYSCALE)
            rec, _ = fixture(E, D, ocr, r, g, handwriting=True)
            with open(os.path.join(a.out, "extended_" + name + ".json"), "w") as f:
                json.dump(rec, f, ensure_ascii=False)
            print(name, "elements", len(rec["doc"]["elements"]))
        return
    S = os.path.join(a.src, "samples")
    rd = lambda f: cv2.imread(os.path.join(S, f), cv2.IMREAD_GRAYSCALE)
    pages = [
        ("natural", rd("03_english_natural_history.jpg")),
        ("dutch", rd("01_dutch_multicol.jpg")),
        ("korean", rd("02_korean_table.jpg")),
        ("arabic", rd("07_arabic_health_table.jpg")),
        ("gazetteer", rd("05_french_heritage_gazetteer.jpg")),
    ]
    d1 = pages[1][1]
    pages.append(("small", cv2.resize(d1, (d1.shape[1] // 2, d1.shape[0] // 2), interpolation=cv2.INTER_AREA)))
    pages.append(("rotated", np.ascontiguousarray(np.rot90(d1, -1))))
    pages.append(("dense", dense_page(pages[-2][1])))
    pages.append(("blankstrip", np.full((200, 800), 255, np.uint8)))
    # Stage 2: maths, and pages read as handwriting. invoice.png is the
    # review page beside the line fixtures.
    inv = cv2.imread(os.path.join(a.out, "..", "readers", "invoice.png"), cv2.IMREAD_GRAYSCALE)
    pages.append(("maths", rd("08_english_scientific_math.jpg")))
    forced = [("handpage", inv), ("handcolumns", pages[5][1]),
              ("handstrip", cv2.imread(os.path.join(a.out, "..", "readers", "hw.png"), cv2.IMREAD_GRAYSCALE))]
    for name, g in forced:
        if not want(name):
            continue
        rec, _ = fixture(E, D, ocr, r, g, handwriting=True)
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        print(name, g.shape, "elements", len(rec["doc"]["elements"]))
    done = {}
    for name, g in pages:
        if not want(name) and not (name == "natural" and want("strip")):
            continue
        rec, _ = fixture(E, D, ocr, r, g)
        done[name] = rec
        if name == "maths":
            print("math lines", rec["math_n"], "continued", sum(1 for e in rec["doc"]["elements"] for l in e.get("lines", []) if isinstance(l, dict) and l.get("cont")))
        if name not in ("rotated", "dense", "blankstrip"):  # the Go tests make these themselves
            cv2.imwrite(os.path.join(a.out, name + ".png"), g)
        with open(os.path.join(a.out, name + ".json"), "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        print(name, g.shape, "rot", (rec["orient"] or {}).get("rot_k"), "elements", len(rec["doc"]["elements"]))
    if not want("strip"):
        if want("cv2ops"):
            with open(os.path.join(a.out, "cv2ops.json"), "w") as f:
                json.dump(cv2ops(), f)
        if want("splice"):
            import pleias_ocr.math1d as M1
            with open(os.path.join(a.out, "splice.json"), "w") as f:
                json.dump(splice_cases(M1), f, ensure_ascii=False)
        return
    # strip: the longest detected line of the natural-history page
    nat = pages[0][1]
    b = max(done["natural"]["det"]["boxes"], key=lambda b: b[2] - b[0])
    H, W = nat.shape
    x0, y0 = max(0, int(b[0]) - 6), max(0, int(b[1]) - 6)
    x1, y1 = min(W, int(b[2]) + 6), min(H, int(b[3]) + 6)
    strip = np.ascontiguousarray(nat[y0:y1, x0:x1])
    rec, _ = fixture(E, D, ocr, r, strip)
    cv2.imwrite(os.path.join(a.out, "strip.png"), strip)
    with open(os.path.join(a.out, "strip.json"), "w") as f:
        json.dump(rec, f, ensure_ascii=False)
    print("strip", strip.shape, "elements", len(rec["doc"]["elements"]))
    with open(os.path.join(a.out, "cv2ops.json"), "w") as f:
        json.dump(cv2ops(), f)


if __name__ == "__main__":
    main()
