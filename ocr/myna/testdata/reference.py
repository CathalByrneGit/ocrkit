"""Writes the reference fixtures from myna-ocr 1.0.0 (Apache-2.0) itself.

    python reference.py ops            > detect_ops.json   (no model; also writes columns.png)
    python reference.py pages MODELS page.png... > detect_pages.json
    python reference.py crops          > crop_ops.json     (no model; also writes strips.png)
    python reference.py recognize MODELS page.png... > read_pages.json
    python reference.py lexicon MODELS             > lexicon_ops.json
    python reference.py repairs MODELS             > repair_ops.json
    python reference.py scripts                       (writes scripts.png)
    python reference.py lines MODELS page.png...   > route_pages.json
    python reference.py ruled                         (writes ruled.png)
    python reference.py layout MODELS page.png...  > layout_pages.json
    python reference.py grid                          (writes grid.png)
    python reference.py tables MODELS page.png...  > table_pages.json
    python reference.py letter                        (writes letter.png)
    python reference.py page MODELS page.png...    > whole_pages.json
    python reference.py turned                        (writes skewed.png, side.png and so on)
    python reference.py upright MODELS page.png... > upright_pages.json
    python reference.py formulas                      (writes formulas.png)
    python reference.py maths MODELS page.png...   > math_pages.json
    python reference.py display MODELS formulas.png > display.json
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


def scripts():
    """A page of several scripts in DejaVu and FreeSerif, for the routing reference."""
    from PIL import Image, ImageDraw, ImageFont
    free = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
    img = Image.new("L", (1000, 760), 255)
    d_ = ImageDraw.Draw(img)
    rows = ["The quarterly report was filed on 14 March 2019.", "Ο καιρός σήμερα είναι πολύ καλός στην Αθήνα.",
            "हिन्दी भारत की राजभाषा है और 2019 में", "தமிழ் ஒரு செம்மொழி ஆகும் மற்றும்",
            "ภาษาไทยเป็นภาษาราชการของประเทศ", "Հայաստանի մայրաքաղաքը Երևանն է",
            "ירושלים היא בירת המדינה מאז", "Invoice total: 1,284.50 EUR (net 30 days)",
            "বাংলা ভাষা বাংলাদেশের রাষ্ট্রভাষা", "ქართული ენა საქართველოს სახელმწიფო ენაა"]
    for i, t in enumerate(rows):
        d_.text((60, 40 + 68 * i), t, font=ImageFont.truetype(free, 30), fill=0)
    d_.rectangle((60, 718, 560, 752), fill=110)
    d_.text((72, 720), "White type on a grey band 2024", font=ImageFont.truetype(free, 26), fill=245)
    img.save("scripts.png")
    # light type on a textured mid-grey ground: read twice, once flipped
    import numpy as np
    rng = np.random.default_rng(11)
    g = np.full((330, 900), 150, np.uint8)
    g[rng.random(g.shape) < 0.03] = 40
    img = Image.fromarray(g)
    d_ = ImageDraw.Draw(img)
    for i, t in enumerate(("Opening hours: Monday to Friday", "Fresh bread baked every morning", "Please ring the bell and wait",
                           "Established 1897 in Galway")):
        d_.text((60, 30 + 74 * i), t, font=ImageFont.truetype(free, 40 - 4 * i), fill=235)
    img.save("textured.png")


def lines(models, paths):
    """The whole line stage (Converter.ocr_segments) as myna-ocr runs it by default."""
    import os
    import cv2
    from myna_ocr.pipeline import Converter
    conv = Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        segs = conv.ocr_segments(g)
        res.append({"page": os.path.abspath(p).split("/ocrkit/")[-1], "lines": [
            {"text": s.text, "box": [round(float(v), 1) for v in s.box], "conf": round(float(s.conf), 5), "hw": bool(s.hw),
             "src": conv._ocr_geo[s.line][4],
             "words": [[round(float(v), 1) for v in b] + [t] for b, t in s.words],
             "alt": s.alt[0] if getattr(s, "alt", None) else ""} for s in segs]})
    return res


def lexicon(models):
    """Word lookups, the out-of-vocabulary tests, visual order and the handwriting arbiter."""
    from myna_ocr import lexicon as X, route as R, labels as L
    from myna_ocr.recognize import Recognizer
    rec = Recognizer(models + "/rec_topk.onnx", models + "/meta.json", 1)
    lex = X.Lexicon(models + "/lexicon_L.txt", rec.chars)
    words = ["the", "The", "government", "govemments", "Athens", "naïve", "don't", "don’t", "zzzz", "a", "",
             "καιρός", "Москва", "straße", "Straße", "überhaupt", "stabitity", "stability", "weelly", "NASA", "iPhone", "HELLO", "McCoy"]
    look = [{"word": w, "in": w in lex.set, "common": w in lex.common, "prefix": bool(lex.is_prefix(w)),
             "suspicious": bool(lex.suspicious(w))} for w in words]
    wrec = Recognizer(models + "/rec_topk_W_wina.onnx", models + "/meta_W_wina.json", 1)
    wlex = X.Lexicon(models + "/lexicon_W.txt", wrec.chars, "w")
    wwords = ["हिन्दी", "ि", "भारत", "भारतत", "বাংলা", "தமிழ்", "Հայաստանի", "क", "abc"]
    wlook = [{"word": w, "visual": L.to_visual(w), "in": L.to_visual(w) in wlex.set,
              "suspicious": bool(wlex.suspicious(L.to_visual(w))), "needs": bool(wlex.line_needs(w))} for w in wwords]
    texts = ["The government said so.", "The govemments said so.", "NASA and iPhone", "see foo_barz now", "Москва и Питер"]
    needs = [{"text": t, "needs": bool(lex.line_needs(t)), "sure": bool(lex.line_needs(t, [0.99] * len(t))),
              "unsure": bool(lex.line_needs(t, [0.5] * len(t)))} for t in texts]
    pairs = [("the style of it", "the styte of it"), ("the styte of it", "the style of it"), ("part 92835 here", "part S2835 here"),
             ("10mm wide", "1Omm wide"), ("(c) 2019 Acme", "O 2019 Acme"), ("© 2019", "c 2019"), ("forty-two men", "forly-two men"),
             ("a b c d", "a x y c d"), ("why not", "why? not"), ("the same", "the same"), ("one two three", "three two one"),
             ("• item one", "item one"), ("“quoted” text", "\"quoted\" text")]
    harm = [{"l": a, "h": b, "harm": R._lex_harm(a, b, lex.set)} for a, b in pairs]
    return {"latin": look, "w": wlook, "needs": needs, "harm": harm}


def repairs(models):
    """The CJK look-alike correction, the Hangul repair and the script fix on made-up readings."""
    import numpy as np
    from myna_ocr import charlm, hangul, scriptfix
    from myna_ocr.recognize import Recognizer
    chars = Recognizer(models + "/rec_topk_C.onnx", models + "/meta_C.json", 1).chars
    cls = {c: i + 1 for i, c in enumerate(chars)}
    rng = np.random.default_rng(5)

    def frames(pool, n):
        T = 3 * n + 2
        topi = np.array([rng.choice(pool, 4, replace=False) for _ in range(T)])
        topv = -np.sort(rng.random((T, 4)) * 5, 1)
        return T, topv.astype(np.float32), topi

    lm = charlm.CharLM(models + "/charlm_C.npz", chars)
    common = [cls[c] for c in "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经十三之进着等部度家电力里如水化高自二理起小物现实量都两体制机当使点从业本去把性好应开它合还因由其些然前外天政四日那社义事平形相全表间样与关各重新线内数正心反你明看原又么利比或但质气第向道命此变条只没结解问意建月公无系军很情者最立代想已通并提直题党程展五果料象员革位入常文总次品式活设及管特件长求老头基资边流路级少图山统接知较将组见计别她手角期根论运农指几九区强放决西被干做必战先回则任取据处队南给色光门即保治北造百规热领七海口东导器压志世金增争济阶油思术极交受联什认六共权收证改清己美再采转更单风切打白教速花带安场身车例真务具万每目至达走积示议声报斗完类八离华名确才科张信马节话米整空元况今集温传土许步群广石记需段研界拉林律叫且究观越织装影算低持音众书布复容儿须际商非验连断深难近矿千周委素技备半办青省列习响约支般史感劳便团往酸历市克何除消构府称太准精值号率族维划选标写存候毛亲快效斯院查江型眼王按格养易置派层片始却专状育厂京识适属圆包火住调满县局照参红细引听该铁价严龙飞" if c in cls]
    idx = np.array(common[:300])
    cjk = []
    for _ in range(60):
        n = int(rng.integers(2, 7))
        T, topv, topi = frames(idx, n)
        seq = [chars[int(topi[3 * j, 0]) - 1] for j in range(n)]
        cs = [float(v) for v in rng.choice([0.4, 0.8, 0.99], n)]
        fr = [3 * j for j in range(n)]
        out, _ = lm.fix(seq, cs, fr, topv, topi)
        cjk.append({"seq": seq, "cs": cs, "fr": fr, "topv": topv.ravel().tolist(), "topi": topi.ravel().tolist(), "out": out})

    rep = hangul.Repair(chars)
    jamo = [cls[c] for c in chars if len(c) == 1 and 0x1100 <= ord(c) <= 0x11FF]
    pool = np.array([cls[c] for c in "ᄀᄂᄃᄅᄆᄋ하ᅥᅩᅮᅳᅵᅢᅦᆨᆫᆯᆼᆷ" if c in cls] + [cls[c] for c in "aM1. " if c in cls])
    ko = []
    for _ in range(250):
        n = int(rng.integers(1, 8))
        T, topv, topi = frames(pool, n)
        seq = [chars[int(rng.choice(pool)) - 1] for _ in range(n)]
        cs = [float(v) for v in rng.random(n).round(3)]
        fr = [3 * j + 1 for j in range(n)]
        xs = [t * 4.0 + 2 for t in fr]
        o = rep.fix(seq, cs, xs, fr, topv, topi)
        ko.append({"seq": seq, "cs": cs, "xs": xs, "fr": fr, "topv": topv.ravel().tolist(), "topi": topi.ravel().tolist(),
                   "out": o[0], "outcs": o[1], "outxs": o[2], "outfr": o[3]})

    texts = ["UпіLаb and XPHMATΙΣΤ", "P/р on Київ сегодня вечером", "code А2А and T34 model", "Ἡ ἡμέρα ἤτανε καλή σήμερα",
             "Ἡ μῆνιν ἄειδε θεὰ", "ВАСЯ пошёл домой с собакой", "Paris 2019: СОСА-СОLА", "имя_файла x1 Ω3", "", "ooo ооо οοο",
             "Ο καιρός σήμερα είναι ωραίος AE"]
    pages = [["Ştefan şi Ţara", "şapte șase"], ["Ankara şehri", "dış işleri"], ["ștrand și ţară", "și șes șir"], ["a ş", "ș"]]
    return {"cjk": cjk, "hangul": ko, "lines": [{"in": t, "out": scriptfix.fix_line(t)} for t in texts],
            "pages": [{"in": p, "out": scriptfix.fix_page_cedilla(p)} for p in pages]}


def ruled():
    """A heading, a paragraph, a ruled table with a shaded head and a list, for the layout reference."""
    from PIL import Image, ImageDraw, ImageFont
    free = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
    img = Image.new("L", (900, 1100), 255)
    d_ = ImageDraw.Draw(img)
    f = lambda n: ImageFont.truetype(free, n)
    d_.text((60, 50), "Annual Report of the Harbour Board", font=f(34), fill=0)
    for i, t in enumerate(("The board met twelve times during the year and approved", "the works set out in the table below, together with the",
                           "maintenance of the north pier and the lighthouse.")):
        d_.text((60, 130 + 32 * i), t, font=f(22), fill=0)
    d_.rectangle((60, 260, 840, 300), fill=170)
    rows = [("Work", "Year", "Cost"), ("North pier", "1897", "1,250"), ("Lighthouse", "1898", "980"),
            ("Dredging", "1899", "2,400"), ("Slipway", "1901", "310")]
    for i, r in enumerate(rows):
        for x, t in zip((75, 460, 660), r):
            d_.text((x, 268 + 42 * i), t, font=f(22), fill=0)
    for i in range(len(rows) + 1):
        d_.line((60, 260 + 42 * i - 2, 840, 260 + 42 * i - 2), fill=0, width=2)
    for x in (60, 440, 640, 840):
        d_.line((x, 258, x, 258 + 42 * len(rows)), fill=0, width=2)
    d_.text((60, 520), "Matters carried forward:", font=f(24), fill=0)
    for i, t in enumerate(("• Repair of the sea wall", "• Purchase of a new crane", "• Audit of the harbour dues")):
        d_.text((80, 565 + 36 * i), t, font=f(22), fill=0)
    d_.text((420, 1050), "- 7 -", font=f(20), fill=0)
    img.save("ruled.png")


def layout(models, paths):
    """Ruling lines and WordGraph's blocks over the line stage's segments."""
    import os
    import cv2
    from myna_ocr.pipeline import Converter
    from myna_ocr.rules import find_rules
    from myna_ocr import wordgraph as WG, structure as S
    conv = Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        segs = conv.ocr_segments(g)
        H, W = g.shape
        sb = np.array([s.box[:4] for s in segs], np.float32).reshape(-1, 4)
        hr, vr = find_rules(g, float(np.median(sb[:, 3] - sb[:, 1])), sb)
        zh = any(s.wspaced is not None for s in segs)
        num = lambda v: [float(x) for x in v]
        words = lambda ws: [num(b) + [t] for b, t in ws]
        one = {"page": os.path.abspath(p).split("/ocrkit/")[-1], "width": W, "height": H, "zh": zh,
               "segs": [{"text": s.text, "box": num(s.box), "size": float(s.size), "line": s.line, "words": words(s.words),
                         "spaced": words(s.wspaced) if s.wspaced is not None else None} for s in segs],
               "hr": hr.tolist(), "vr": vr.tolist()}
        st = conv.structure_zh if zh and conv.structure_zh is not None else conv.structure
        one["blocks"] = [{"label": b.label, "segs": [int(i) for i in b.segs]} for b in st.blocks(segs, W, H, (hr, vr))]
        if "ruled" in p:
            ws, _ = S._words(segs)
            f, ids, nb, nbm, ef = WG.prepare(ws, W, H, (hr, vr))
            one["feats"] = f.ravel().tolist(); one["ids"] = ids.tolist(); one["nb"] = nb.ravel().tolist()
            one["nbm"] = nbm.ravel().astype(int).tolist(); one["ef"] = ef.ravel().tolist()
        res.append(one)
    return res


def grid():
    """A ruled table with a heading over two columns and a cell spanning two rows, and an unruled one."""
    from PIL import Image, ImageDraw, ImageFont
    free = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
    img = Image.new("L", (900, 900), 255)
    d_ = ImageDraw.Draw(img)
    f = lambda n: ImageFont.truetype(free, n)
    put = lambda x, y, t, n=22: d_.text((x, y), t, font=f(n), fill=0)
    put(60, 40, "Table 1. Tonnage landed at the two quays", 26)
    for y in (90, 180, 228, 276, 324):
        d_.line((60 if y in (90, 180, 324) else 260, y, 840, y), fill=0, width=2)
    d_.line((440, 135, 840, 135), fill=0, width=2)
    for x in (60, 260, 440, 840):
        d_.line((x, 90, x, 324), fill=0, width=2)
    d_.line((640, 135, 640, 324), fill=0, width=2)
    put(75, 120, "Port"); put(275, 120, "Year"); put(560, 100, "Landed (tons)")
    put(470, 145, "North quay"); put(670, 145, "South quay")
    put(75, 215, "Kil-"); put(75, 243, "rush")
    for i, r in enumerate((("1897", "1,250", "310"), ("1898", "980", "275"), ("1899", "2,400", "512"))):
        for x, t in zip((275, 470, 670), r):
            put(x, 192 + 48 * i, t)
    put(60, 400, "The returns below were not ruled by the clerk.")
    for i, r in enumerate((("Vessel", "Master", "Berth"), ("Aurora", "J. Keane", "2"), ("Bright Star", "M. Daly", "5"),
                           ("Curlew", "P. Shaw", "11"), ("Dolphin", "A. Roche", "3"))):
        for x, t in zip((80, 380, 660), r):
            put(x, 460 + 40 * i, t)
    img.save("grid.png")


def tables(models, paths):
    """Blocks with their tables' HTML, before the label clean-ups."""
    import os
    import cv2
    import myna_ocr.pipeline as P
    P._relabel = lambda *a: None
    conv = P.Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        segs = conv.ocr_segments(g)
        num = lambda v: [float(x) for x in v]
        words = lambda ws: [num(b) + [t] for b, t in ws]
        one = {"page": os.path.abspath(p).split("/ocrkit/")[-1], "width": g.shape[1], "height": g.shape[0],
               "segs": [{"text": s.text, "box": num(s.box), "size": float(s.size), "line": s.line, "words": words(s.words),
                         "spaced": words(s.wspaced) if s.wspaced is not None else None,
                         "alt": None if s.alt is None else s.alt[0],
                         "altwords": None if s.alt is None else words(s.alt[1])} for s in segs]}
        blocks = conv._blocks(g, segs, {})
        one["blocks"] = [{"label": b.label, "segs": [int(i) for i in b.segs], "html": b.html or ""} for b in blocks]
        res.append(one)
    return res


def letter():
    """A page with a running head, a footer link, a page number, a salutation, numbered headings and two columns
    with a word hyphenated across them."""
    from PIL import Image, ImageDraw, ImageFont
    free = "/usr/share/fonts/truetype/freefont/FreeSerif.ttf"
    img = Image.new("L", (1000, 1300), 255)
    d_ = ImageDraw.Draw(img)
    f = lambda n: ImageFont.truetype(free, n)
    put = lambda x, y, t, n=22: d_.text((x, y), t, font=f(n), fill=0)
    put(60, 20, "Journal of Harbour Studies, Vol. 4, No. 2", 18)
    put(60, 110, "Notes on the Quays", 40)
    put(60, 185, "Dear Sir or Madam,", 24)
    put(60, 240, "1. The north quay", 28)
    left = ("The quay was begun in the spring", "of that year and the masons were", "paid by the measured yard. Stone",
            "came by sea from the quarry at", "the head of the bay, and the work", "went on until the winter gales",
            "made it impossible to land any-")
    right = ("thing further. In the following", "season the engineer reported that", "the foundations had settled and",
             "that a further sum would be", "needed before the parapet could", "be raised. The board agreed to",
             "this after some discussion.")
    for i, t in enumerate(left):
        put(60, 295 + 32 * i, t)
    for i, t in enumerate(right):
        put(530, 295 + 32 * i, t)
    put(60, 560, "2. The south quay", 28)
    for i, t in enumerate(("Nothing was done to the south quay in these years, although the", "pilots complained of its condition more than once.")):
        put(60, 615 + 32 * i, t)
    put(60, 720, "Yours faithfully,", 22)
    put(60, 760, "The Harbour Master", 22)
    put(480, 1180, "12", 20)
    put(60, 1255, "https://example.org/harbour/notes", 18)
    img.save("letter.png")


def page(models, paths):
    """Whole pages from the line stage's segments: order, labels, text and HTML. Formulas are left out."""
    import os
    import cv2
    import myna_ocr.pipeline as P
    from myna_ocr import render as R
    P.MATHV1 = False
    conv = P.Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        segs = conv.ocr_segments(g)
        num = lambda v: [float(x) for x in v]
        words = lambda ws: [num(b) + [t] for b, t in ws]
        one = {"page": os.path.abspath(p).split("/ocrkit/")[-1], "width": g.shape[1], "height": g.shape[0],
               "segs": [{"text": s.text, "box": num(s.box), "size": float(s.size), "line": s.line, "conf": float(s.conf),
                         "words": words(s.words), "spaced": words(s.wspaced) if s.wspaced is not None else None,
                         "alt": None if s.alt is None else s.alt[0],
                         "altwords": None if s.alt is None else words(s.alt[1])} for s in segs]}
        pg = conv._finish(g, segs, "ocr", {})
        one["blocks"] = [{"label": b.label, "text": R.block_text(pg, b.segs)} for b in pg.blocks]
        one["html"] = pg.html
        res.append(one)
    return res


def turned():
    """letter.png skewed, on its side both ways and upside down; ruled.png skewed the other way."""
    import cv2
    import numpy as np
    g = cv2.imread("letter.png", cv2.IMREAD_GRAYSCALE)
    for name, src, a in (("skewed.png", g, 2.3), ("leaning.png", cv2.imread("ruled.png", cv2.IMREAD_GRAYSCALE), -1.6)):
        H, W = src.shape
        M = cv2.getRotationMatrix2D((W / 2, H / 2), a, 1.0)
        cv2.imwrite(name, cv2.warpAffine(src, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=255))
    for name, k in (("side.png", 1), ("down.png", 2), ("otherside.png", 3)):
        cv2.imwrite(name, np.ascontiguousarray(np.rot90(g, k)))


def upright(models, paths):
    """How each page is straightened and turned, and what is read on it."""
    import os
    import hashlib
    import cv2
    import numpy as np
    import myna_ocr.pipeline as P
    P.MATHV1 = False
    conv = P.Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        d, a = P._deskew(g)
        k, lines = conv.orient(d)
        probe = conv.det(d)
        c0, c2 = conv._sample_conf(d, probe)
        u, down = conv._sample_net(d, probe)
        pg = conv.page_from_image(g)
        res.append({"page": os.path.abspath(p).split("/ocrkit/")[-1], "angle": float(a), "turns": int(k),
                    "deskewed": hashlib.sha256(np.ascontiguousarray(d).tobytes()).hexdigest(),
                    "read": [c0, c2], "net": [u, down], "html": pg.html,
                    "boxes": [[float(v) for v in b.box[:4]] for b in pg.blocks]})
    return res


def formulas():
    """Displayed and inline formulas among prose: a fraction, powers, a sum, a numbered equation and a derivation."""
    from PIL import Image, ImageDraw, ImageFont
    free = "/usr/share/fonts/truetype/freefont/"
    img = Image.new("L", (900, 1100), 255)
    d_ = ImageDraw.Draw(img)
    f = lambda n, s="FreeSerif": ImageFont.truetype(free + s + ".ttf", n)
    put = lambda x, y, t, n=24, s="FreeSerif": d_.text((x, y), t, font=f(n, s), fill=0)
    it = "FreeSerifItalic"
    put(60, 40, "1. Falling bodies", 32)
    put(60, 110, "The distance fallen grows as the square of the time, and we write")
    put(360, 170, "s = ½ g t²", 34, it)
    put(780, 176, "(1)")
    put(60, 240, "where g ≈ 9.81 and t ≥ 0. Solving for the time gives")
    put(300, 318, "t =", 34, it)
    d_.text((372, 298), "2s", font=f(32, it), fill=0)
    d_.line((366, 340, 424, 340), fill=0, width=2)
    d_.text((382, 342), "g", font=f(32, it), fill=0)
    put(60, 420, "so that doubling the height multiplies it by √2 and no more. In all")
    put(60, 454, "such cases the energy E = mc² is not at issue.")
    put(330, 520, "∑ k = n(n + 1) / 2", 36, it)
    put(60, 610, "The same argument, step by step:")
    put(300, 660, "v = g t", 34, it)
    put(300, 710, "s = v t / 2", 34, it)
    put(300, 760, "= g t² / 2", 34, it)
    put(60, 850, "The last line is equation (1) again, which was to be shown.")
    img.save("formulas.png")


def maths(models, paths):
    """Formulas found, read and set into the page."""
    import os
    import cv2
    import numpy as np
    import myna_ocr.pipeline as P
    from myna_ocr import crop as C
    conv = P.Converter(models, threads=1)
    res = []
    for p in paths:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        boxes = conv.mathv1.detect(g, thr=(P.MATHV1_THR, P.INL_THR))
        reads = []
        for b in boxes:
            x0, y0, x1, y1 = b[:4]
            m = P.MATHV1_MARGIN * max(y1 - y0, 4.0)
            crop = g[max(0, int(y0 - m)):min(g.shape[0], int(y1 + m)), max(0, int(x0 - m)):min(g.shape[1], int(x1 + m))]
            if crop.size >= 64:
                latex, c, _ = conv.mathv1.read(crop, C.ink_map)
                reads.append({"crop": [max(0, int(x0 - m)), max(0, int(y0 - m)), min(g.shape[1], int(x1 + m)),
                                       min(g.shape[0], int(y1 + m))], "latex": latex, "conf": c})
        pg = conv.page_from_image(g)
        res.append({"page": os.path.abspath(p).split("/ocrkit/")[-1], "boxes": [[float(v) for v in b] for b in boxes],
                    "reads": reads, "html": pg.html})
    return res


# lines laid over formulas.png by hand: a derivation in three rows, a label
# and two bits of prose that only the second look at unboxed lines reads
FORMULA_LINES = [
    ("v = g t", [298, 668, 422, 700]), ("s = v t / 2", [298, 716, 466, 752]), ("= g t + 2", [298, 766, 466, 804]),
    ("s = g t + 1", [355, 172, 512, 212]), ("(1)", [778, 172, 815, 208]),
    ("E = mc + x", [318, 452, 418, 486]), ("g = 9 + t", [126, 238, 214, 270]),
    ("so that doubling the height multiplies it and no more in all", [60, 418, 760, 452]),
]


def display(models, path):
    """The display pass and the proposals on lines given by hand."""
    import cv2
    import numpy as np
    import myna_ocr.pipeline as P
    from myna_ocr import crop as C
    conv = P.Converter(models, threads=1)
    g = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    segs = []
    for i, (t, b) in enumerate(FORMULA_LINES):
        bx = np.array(b, np.float32)
        segs.append(P.Seg(text=t, box=bx, size=30.0, source="ocr", conf=0.9, words=[(bx.copy(), t)], line=i))
    out = conv._scan_math_v1(g, segs)
    pieces = []
    for box, lines in (([290, 660, 480, 810], [0, 1, 2]), ([100, 660, 700, 810], [0, 1, 2]), ([290, 300, 440, 390], [0, 1])):
        x0, y0, x1, y1 = box
        ls = [(b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0) for b in (FORMULA_LINES[i][1] for i in lines)]
        if lines == [0, 1]:
            ls = [(10, 5, 130, 40), (10, 45, 130, 80)]
        pieces.append({"box": box, "lines": ls,
                       "pieces": [list(map(int, q)) for q in P._math_pieces(C.ink_map(np.ascontiguousarray(g[y0:y1, x0:x1])), ls)]})
    return {"lines": [[t, b] for t, b in FORMULA_LINES], "pieces": pieces,
            "out": [[s.text, [float(v) for v in s.box], float(s.conf)] for s in out]}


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
    if what == "ruled":
        sys.exit(ruled())
    if what == "grid":
        sys.exit(grid())
    if what == "letter":
        sys.exit(letter())
    if what == "turned":
        sys.exit(turned())
    if what == "formulas":
        sys.exit(formulas())
    if what == "scripts":
        sys.exit(scripts())
    out = ops() if what == "ops" else crops() if what == "crops" else lexicon(sys.argv[2]) if what == "lexicon" else \
        repairs(sys.argv[2]) if what == "repairs" else \
        {"pages": pages, "recognize": recognize, "lines": lines, "layout": layout, "tables": tables, "page": page, "upright": upright, "maths": maths, "display": lambda m, p: display(m, p[0])}[what](sys.argv[2], sys.argv[3:])
    print(json.dumps(out, separators=(",", ":")))
