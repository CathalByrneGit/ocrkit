# Reference output from LiteParse

The program behind `../ops.json` and the page parity test. It runs LiteParse's
own OCRia code, outside the rest of LiteParse.

1. Check out run-llama/liteparse at `1d7542d827d0adf7c20c2babce4a5ff7703324a8`.
2. Copy `crates/liteparse/src/ocr/ocria/` to `src/ocr/ocria/` here, and
   `main.rs` and `fx.rs` to `src/main.rs` and `src/ocr/ocria/fx.rs`.
3. Add `pub mod fx;` to `src/ocr/ocria/mod.rs`, and make `visual_to_logical`
   in `rec.rs` `pub`.
4. `cargo build --release`, and set `ORT_DYLIB_PATH` to an onnxruntime 1.32
   library.

`ocria-ref ops` prints `ops.json`, which involves no model. For pages,
`ocria-ref <models> <width> <height> page.rgb` prints the lines of a raw RGB
image; save them as `name.json` beside the same pixels as `name.png`, then

```sh
OCRKIT_OCRIA_MODELS=<models> OCRKIT_OCRIA_REF=<that directory> go test ./ocr/ocria
```

The models' licence covers their output too, so do not commit either.
