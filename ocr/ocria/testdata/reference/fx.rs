//! Writes ops.json: LiteParse's image and text routines on synthetic inputs.
use super::det::{merge_collinear, order_quad};
use super::img::*;
use super::page;
use super::rec::visual_to_logical;
use super::Quad;
use serde_json::{json, Value};

fn rng(s: &mut u64) -> u64 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    *s
}

pub fn synth(w: usize, h: usize, ch: usize) -> Img {
    let mut img = Img::new(w, h, ch);
    let mut s = 0x9e3779b97f4a7c15u64;
    for v in img.data.iter_mut() {
        *v = (rng(&mut s) >> 24) as u8;
    }
    img
}

fn sha(b: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

pub fn ops() -> Value {
    let img = synth(97, 61, 3);
    let gray = img.mean_gray();
    let mut resize = Vec::new();
    for (w, h) in [(40, 23), (97, 61), (200, 130), (48, 61), (97, 30), (32, 32), (130, 20), (31, 90)] {
        resize.push(json!({"w": w, "h": h, "area": sha(&resize_area(&img, w, h).data),
            "linear": sha(&resize_linear(&img, w, h).data), "gray_area": sha(&resize_area(&gray, w, h).data)}));
    }
    let quads: [Quad; 4] = [
        [[3.0, 4.0], [80.5, 6.0], [79.0, 30.2], [2.0, 27.0]],
        [[-5.0, 40.0], [50.0, 35.0], [55.0, 70.0], [0.0, 75.0]],
        [[10.0, 2.0], [22.0, 2.0], [22.0, 55.0], [10.0, 55.0]],
        [[90.0, 50.0], [96.0, 52.0], [95.0, 60.0], [89.0, 58.0]],
    ];
    let crops: Vec<Value> = quads.iter().map(|q| { let c = page::crop(&img, q); json!({"q": q, "w": c.w, "h": c.h, "sha": sha(&c.data)}) }).collect();
    let mut s = 7u64;
    let mut hulls = Vec::new();
    for n in [2usize, 3, 4, 9, 30] {
        let pts: Vec<(f32, f32)> = (0..n).map(|_| ((rng(&mut s) % 50) as f32, (rng(&mut s) % 20) as f32)).collect();
        let r = min_area_rect(&pts);
        hulls.push(json!({"pts": pts, "rect": [r.cx, r.cy, r.w, r.h, r.angle], "box": box_points(&r), "ordered": order_quad(&box_points(&r))}));
    }
    let line: Vec<Quad> = [(0.0f32, 40.0f32, 10.0f32), (46.0, 90.0, 10.5), (200.0, 240.0, 10.0), (0.0, 30.0, 40.0), (33.0, 80.0, 41.0), (84.0, 99.0, 40.0)]
        .iter().map(|&(a, b, y)| [[a, y], [b, y], [b, y + 12.0], [a, y + 12.0]]).collect();
    let merged = json!({"in": line, "out": merge_collinear(&line, 0.6)});
    let latin: Vec<Value> = ["Тhe сat sаt", "ΑΒ test αο", "Москва и Kиeв", "١٢٣ abc ٤", "हिन्दी ๐ ok๐", "plain text", "  two  spaces ", "ТОМ 1", "неllo wοrld", "ՕՍ Lab"]
        .iter().map(|t| json!({"in": t, "out": page::clean_latin(t), "junk": page::is_junk(&page::clean_latin(t), 0.7), "short": page::is_short_token(t),
            "scripts": [page::script_chars(0, t), page::script_chars(1, t), page::script_chars(2, t), page::script_chars(3, t)]})).collect();
    let bidi: Vec<Value> = ["םולש םלוע", "abc ءاملا 12.5 def", "(אב) גד [12] ה", "السعر: 45% (2019)", "ﺔﻴﺑﺮﻌﻟﺍ 2015-2016 ﻲﻓ", "١٢٣ مقر", "OK עברית", "א, ב. ג! 3,000 $5", "مَرْحَبًا \"ABC\" «גד»", "a(ב)c"]
        .iter().map(|t| json!({"in": t, "out": visual_to_logical(t)})).collect();
    json!({"synth": sha(&img.data), "gray": sha(&gray.data), "luma": sha(&img.to_gray().data), "resize": resize, "crops": crops, "hulls": hulls, "merge": merged, "latin": latin, "bidi": bidi,
        "otsu": otsu(gray.data.iter().copied())})
}
