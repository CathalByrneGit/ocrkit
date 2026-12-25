#![allow(dead_code, unused)]
//! Runs LiteParse's OCRia engine on one raw RGB image: width height file.rgb
mod error {
    #[derive(Debug, thiserror::Error)]
    pub enum LiteParseError {
        #[error("{0}")]
        Ocr(String),
        #[error("{0}")]
        Config(String),
    }
}
mod ocr {
    use serde::{Deserialize, Serialize};
    pub mod ocria;

    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct OcrWord {
        pub text: String,
        pub bbox: [f32; 4],
    }
    #[derive(Debug, Clone, Serialize, Deserialize)]
    pub struct OcrResult {
        pub text: String,
        pub bbox: [f32; 4],
        pub confidence: f32,
        pub polygon: Option<[[f32; 2]; 4]>,
        pub words: Vec<OcrWord>,
        pub rotation: Option<f32>,
        pub faint: bool,
    }
    pub type OcrFuture<'a> = std::pin::Pin<Box<dyn std::future::Future<Output = Result<Vec<OcrResult>, Box<dyn std::error::Error + Send + Sync>>> + Send + 'a>>;
    pub struct OcrOptions {
        pub language: String,
        pub dpi: f32,
        pub request_fields: std::collections::BTreeMap<String, String>,
        pub tiling: bool,
        pub native_text: bool,
    }
    pub trait OcrEngine: Send + Sync {
        fn name(&self) -> &str;
        fn recognize<'a, 'b: 'a, 'c: 'a>(&'a self, image_data: &'c [u8], width: u32, height: u32, options: &'b OcrOptions) -> OcrFuture<'a>;
    }
}

use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a[1] == "ops" {
        println!("{}", ocr::ocria::fx::ops());
        return;
    }
    let (dir, w, h): (&str, u32, u32) = (&a[1], a[2].parse().unwrap(), a[3].parse().unwrap());
    let opts = ocr::ocria::OcriaOptions { threads: 1, ..Default::default() };
    let e = ocr::ocria::OcriaEngine::load(Path::new(dir), None, opts).unwrap();
    for f in &a[4..] {
        let rgb = std::fs::read(f).unwrap();
        let out = e.run(&rgb, w, h).unwrap();
        println!("{}", serde_json::to_string(&out).unwrap());
    }
}
