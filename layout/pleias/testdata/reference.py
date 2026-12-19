"""Reference fixtures for layout/pleias, made with Pleias-OCR's own Python.

Run by hand (needs onnxruntime, opencv-python-headless, numpy, pillow):

    python3 -I reference.py --src DIR --onnx DIR --ocr page.ocr.json \
        --image page.png --out page.json

--src is a checkout of PleIAs/Pleias-OCR (the directory holding pleias_ocr/),
--onnx the directory holding rel2.onnx and rel2_gemb.npy, --ocr the output of
'ocrkit json' for the image. The script mirrors the table branch of
pleias_ocr.layout.RelV2Layout.assemble_page with Pleias's own functions, and
writes what layout/pleias's Go tests compare against.

One deliberate difference: elements are gathered in sorted line order rather
than by Pleias's reading-order decoder, which ocrkit does not port.
"""
import argparse
import json
import sys
import types
from collections import Counter

import cv2
import numpy as np
import onnxruntime as ort


def load_pleias(src):
    # Register the package without running its __init__, which imports the
    # whole OCR engine.
    pkg = types.ModuleType("pleias_ocr")
    pkg.__path__ = [src + "/pleias_ocr"]
    sys.modules["pleias_ocr"] = pkg
    vend = types.ModuleType("pleias_ocr._vendor")
    vend.__path__ = [src + "/pleias_ocr/_vendor"]
    sys.modules["pleias_ocr._vendor"] = vend
    import pleias_ocr.layout as L
    import pleias_ocr._vendor.tablefmt as TF2
    from pleias_ocr.runtime import sigmoid
    return L, TF2, sigmoid


def r6(a):
    return np.round(np.asarray(a, np.float64), 6).tolist()


def main():
    ap = argparse.ArgumentParser()
    for k in ("src", "onnx", "ocr", "image", "out"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    L, TF2, sigmoid = load_pleias(a.src)

    page = json.load(open(a.ocr))["pages"][0]
    src_lines = [{"bbox": [l["bbox"]["x0"], l["bbox"]["y0"], l["bbox"]["x1"], l["bbox"]["y1"]], "text": l["text"]}
                 for l in page["lines"]]
    img = cv2.cvtColor(cv2.imread(a.image, cv2.IMREAD_COLOR), cv2.COLOR_BGR2GRAY)
    Hh, Ww = img.shape[:2]

    S_ = sorted(range(len(src_lines)), key=lambda i: (round((src_lines[i]["bbox"][1] + src_lines[i]["bbox"][3]) / 2 / 8), src_lines[i]["bbox"][0]))
    S_ = S_[:L.MAXL]
    lines = [src_lines[i] for i in S_]
    n = len(lines)

    f_base, bags = L.base_feats(lines, Ww, Hh)
    rmaps = L.rule_maps(img)
    hr_map = rmaps[0]
    f_rule = L.rule_feats(lines, rmaps)
    f_vis = L.vis_feats(img, lines)
    f_arr = np.array([x + y + z for x, y, z in zip(f_base, f_rule, f_vis)], np.float32)[None]
    gemb = np.load(a.onnx + "/rel2_gemb.npy").astype(np.float32, copy=False)
    ge = np.zeros((1, n, gemb.shape[1]), np.float32)
    for i, bag in enumerate(bags):
        if bag:
            ge[0, i] = gemb[bag].mean(axis=0)

    sess = ort.InferenceSession(a.onnx + "/rel2.onnx", providers=["CPUExecutionProvider"])
    ins = sess.get_inputs()
    emb_dim = ins[2].shape[-1]
    feed = {ins[0].name: f_arr, ins[1].name: ge,
            ins[2].name: np.zeros((1, n, emb_dim), np.float32), ins[3].name: np.zeros((1, n), np.float32)}
    outs = sess.run(None, feed)
    names = ["succ", "start", "same", "cell", "cls", "row", "col", "before", "cspan", "rspan"]
    o = {k: v[0] for k, v in zip(names, outs)}

    cls_l = o["cls"].argmax(axis=-1).tolist()
    cs0 = o["cspan"].argmax(axis=-1).tolist()
    rs0 = o["rspan"].argmax(axis=-1).tolist()
    grp = L.groups(o["same"], n, 0.0)
    rowp = sigmoid(o["row"]).tolist()
    colp = sigmoid(o["col"]).tolist()
    cep, rop, cop = sigmoid(o["cell"]), sigmoid(o["row"]), sigmoid(o["col"])
    cg_mat = np.minimum(0.5 * (cep + cep.T), np.minimum(0.5 * (rop + rop.T), 0.5 * (cop + cop.T))).tolist()
    cg_map = L.strict_groups(cg_mat, list(range(n)), lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
    cellg = [cg_map[i] for i in range(n)]

    by = {}
    for i in range(n):
        if L.CLASSES[cls_l[i]] == "noise":
            continue
        by.setdefault(grp[i], []).append(i)
    tables = []
    for idx in by.values():
        cl_name = Counter(L.CLASSES[cls_l[i]] for i in idx).most_common(1)[0][0]
        if cl_name not in ("table_cell", "table_header"):
            continue
        t_rowg = L.strict_groups(rowp, idx, lambda i: (lines[i]["bbox"][1], lines[i]["bbox"][0]))
        t_colg = L.strict_groups(colp, idx, lambda i: (lines[i]["bbox"][0], lines[i]["bbox"][1]))
        lv = {i: {"bbox": lines[i]["bbox"], "text": lines[i]["text"]} for i in idx}
        cg = {i: cellg[i] for i in idx}
        res = TF2.build(lv, idx, dict(t_rowg), dict(t_colg), cg, lambda i: L.CLASSES[cls_l[i]] == "table_header",
                        hr_map=hr_map, cspan_pred={i: cs0[i] for i in idx}, rspan_pred={i: rs0[i] for i in idx})
        tables.append({"idx": idx, "rowg": {str(k): v for k, v in t_rowg.items()},
                       "colg": {str(k): v for k, v in t_colg.items()},
                       "cspan": {str(i): cs0[i] for i in idx}, "rspan": {str(i): rs0[i] for i in idx},
                       "result": res})

    out = {
        "width": Ww, "height": Hh, "lines": src_lines, "order": S_,
        "feats": r6(f_arr[0]), "bags": bags, "ge": r6(ge[0]),
        "out": {k: r6(v) for k, v in o.items()},
        "cls": cls_l, "grp": grp, "cellg": cellg, "tables": tables,
    }
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
