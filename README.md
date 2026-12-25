# ocrkit

OCR for images and PDFs in one Go binary, running locally. It turns documents
into text, Markdown, JSON or CSV, and pulls out the fields you ask for.

```sh
ocrkit md invoice.png                  # Markdown
ocrkit csv -what tables invoice.png    # tables as CSV
ocrkit serve                           # web UI on http://127.0.0.1:8080
ocrkit tui *.png                       # terminal UI
ocrkit mcp                             # MCP server for agents
```

The first run downloads a model (10 MB by default).

![Web UI: fields with their sources, and the page they were read from](docs/screenshots/web-extract.png)

## Install

With Go:

```sh
go install github.com/CathalByrneGit/ocrkit/cmd/ocrkit@latest
```

PDFs also need `pdftoppm` (Poppler) or `mutool` on your `PATH`.

## A whole document pipeline

Each run reads the pages, finds lines, works out the layout and tables, then
fills your schema. Every value records where on the page it came from, and
doubtful ones are flagged for review.

```sh
ocrkit schema sample.pdf > s.json                              # draft a schema
ocrkit extract -schema s.json invoice.pdf                      # one document to JSON
ocrkit csv -what records -schema s.json -o out.csv docs/*.pdf  # a batch, one row each
```

A schema can be as simple as this:

```json
{"invoice_number": "string", "total_due": "money",
 "lines": {"type": "array", "items": {"sku": "string", "qty": "integer", "amount": "money"}}}
```

For tables with wrapped cells or spanning headers, add `-layout pleias`.

## Models

```sh
ocrkit models list                      # reviewed models
ocrkit md -model ppocr-v6-small scan.png
ocrkit models update                    # latest list from ocr-formulas
```

PaddleOCR v3, v5 and v6 models are reviewed, covering Latin, Chinese,
Japanese, Korean, Cyrillic, Greek, Arabic, Indic and Thai scripts. Their
definitions come from [ocr-formulas](https://github.com/CathalByrneGit/ocr-formulas).
Other ONNX models on Hugging Face can be installed, but are not reviewed.

## Pleias readers

[Pleias-OCR](https://huggingface.co/PleIAs/Pleias-OCR) models can replace
ocrkit's own pipeline, for pages ocrkit's models do not suit:

```sh
ocrkit md -model pleias-document report.pdf     # print, handwriting, maths and tables
ocrkit md -model pleias-extended-document a.pdf  # also CJK, Arabic, Hebrew... handwriting
ocrkit md -model pleias-printed report.pdf      # printed pages only, smaller download
ocrkit text -model pleias-handwriting note.png  # pages of Latin handwriting
ocrkit text -model pleias-math-line eq.png      # one formula, to LaTeX
```

## Myna reader

Whole scanned pages in many scripts, with layout, tables and maths: a Go
port of [myna-ocr](https://pypi.org/project/myna-ocr/) (Apache 2.0).

```sh
ocrkit md -model myna-document scan.pdf       # 58 MB on first use
```

## OCRia-nano reader

Whole pages in Latin, CJK, right-to-left and other scripts. Its models are
[LlamaIndex's](https://huggingface.co/llamaindex/OCRia-nano) and are **not
open source**: the licence bars organisations with over $2M revenue or
funding except for personal use or research, and use within competing OCR
products except for research. Read it, then:

```sh
ocrkit models pull -accept-license ocria-nano-document   # 28 MB
ocrkit md -model ocria-nano-document scan.pdf
```

## Limits

- `pleias-document` reads handwriting in Latin script only;
  `pleias-extended-document` reads other scripts too. Pleias's
  historical-script, music and Engram extras are not included.
- `myna-document` reads page images only: unlike myna-ocr it does not use a
  PDF's text layer, and writes no searchable PDF.

## More

- [Guide](docs/guide.md): schemas, models, settings, tables, web and terminal UI
- Build from source: `make build` (`make embed` for an offline binary).
  It runs on [goonnx](https://github.com/CathalByrneGit/goonnx), a pure-Go ONNX runtime.
- MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE).
