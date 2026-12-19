# ocrkit

A portable OCR toolkit in one static Go binary: OCR, image or PDF to Markdown,
plain text, JSON, schema-driven field extraction and CSV export. It runs
PaddleOCR models on [goonnx](../goonnx), a pure-Go ONNX runtime, and can search
and install ONNX models from Hugging Face.

```sh
ocrkit md invoice.png                 # Markdown
ocrkit extract -schema s.json a.pdf   # JSON fields
ocrkit csv -what tables invoice.png   # CSV
ocrkit tui *.png                      # terminal UI
ocrkit serve                          # web UI on http://127.0.0.1:8080
ocrkit models search paddleocr        # Hugging Face search, with links
```

## Terminal UI

Built on Bubble Tea v2 and the `go.kenn.io/kit` terminal packages: split
layout, Markdown rendering, help footer and overlays. It uses the kit-ui
palette and picks light or dark from the terminal background. Hub results
and files are OSC 8 links.

![TUI](docs/screenshots/tui-md.png)

## Web UI

A Svelte 5 app made from [kit-ui](https://github.com/kenn-io/kit-ui)
components, in `web/ui`. `make web` builds it into `web/static`, which the
binary embeds. kit-ui is pinned to a commit SHA in `web/ui/package.json`.
Only the shiki grammars the UI uses (JSON, YAML) are bundled; see
`web/ui/vite.config.ts`.

For development, run `ocrkit serve` and `npm run dev` in `web/ui`. Vite
proxies `/api` to port 8080.

![Web](docs/screenshots/web-markdown.png)

## Build

```sh
make build    # bin/ocrkit, models download on first use
make embed    # offline binary with a language pack compiled in
make web      # rebuild the web UI
make dist     # cross-compile for linux, darwin and windows on amd64 and arm64
```
