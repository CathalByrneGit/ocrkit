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
ocrkit models search paddleocr        # Hugging Face search, with sizes and links
ocrkit schema sample.pdf > s.json     # suggest a schema from a sample
ocrkit csv -what records -schema s.json -o out.csv docs/*.pdf   # batch, one row per document
ocrkit mcp                            # MCP server for agents
```

## Extraction you can check

Inspired by hosted tools such as LlamaExtract, all of it runs locally:

- **Citations.** Every extracted value records the page, a bounding box (word-level
  where possible) and the OCR line it came from. The web UI shows a crop of
  that region beside each value, and the locate button highlights it on the page.
- **Confidence and review.** Each field's confidence combines OCR confidence with
  how the value was found (`key_value` > `label` > `table` > `pattern` > `entity`).
  Fields below the review threshold (default 0.8), and missing ones, are flagged.
- **Suggest from a sample.** `ocrkit schema` or the web UI's "Suggest from document"
  drafts a schema from the key/values, sections (as nested objects) and tables found. Edit it in the field builder
  or as JSON.
- **Batch.** `extract -jsonl` writes one JSON record per document. `csv -what records`
  writes one row per document, plus `min_confidence` and `review` columns.
- **Agents.** `ocrkit mcp` speaks the Model Context Protocol over stdio, with the tools
  `parse_document`, `extract_fields`, `suggest_schema` and `list_models`.

## Schemas

Schemas nest to any depth. Each of these is accepted:

```json
{
  "invoice_number": "string",
  "bill_to": {"name": "string", "address": "string", "email": "email"},
  "lines": {"type": "array", "items": {"product": {"sku": "string", "name": "string"}, "qty": "integer", "amount": "money"}},
  "tags": {"type": "array", "items": "string"}
}
```

- A plain map of field names to types. A map nested inside it is an object.
- `{"fields": {...}}` with types, `labels` (the words printed on the page), `pattern`
  and `items` per field.
- JSON Schema with `properties`, `items`, `format`, `anyOf` and `$ref`/`$defs`. This
  means the output of Pydantic's `model_json_schema()` or `zod-to-json-schema` can be
  used directly.

How nested fields are filled:
- **Objects.** An object is matched to the section of the page under its label
  ("Bill to:", "Ship to:"). Its fields are then looked up inside that section only,
  so two email addresses on one invoice don't get mixed up. Unlabelled lines in a
  section fill fields called `name` and `address`.
- **Tables.** An array of objects maps onto table columns. Nested row fields such as
  `product.sku` match a "SKU" header.
- **Lists.** An array of a scalar type reads a bullet list under a matching heading,
  or a table column.

Citations are keyed by dotted path (`bill_to.email`, `lines`). CSV output flattens the
values the same way: `lines[0].product.sku`.

## Models and settings

Models come from a language pack by default. To use models installed from
Hugging Face, choose **Pick models** in the web UI, or select them on the TUI's
Models screen (`enter`). Each slot (detection, recognition, dictionary) is set
separately. On the CLI, use `-det/-rec/-dict hf:owner/repo/path`.

**Advanced settings** apply per run, from the web UI's panel, the TUI's `A`
overlay or CLI flags:

| Setting | Default | Effect |
| --- | --- | --- |
| preset | balanced | `fast` (736 px, 150 DPI), `balanced`, `accurate` (1600 px, 300 DPI, keeps fainter text) |
| detector size `-max-side` | 960 | longest side fed to the detector; raise for small print |
| pixel / box threshold | 0.3 / 0.6 | detection sensitivity |
| box expansion `-unclip` | 1.8 | grow boxes before recognition |
| min line confidence `-min-conf` | 0.5 | drop uncertain lines |
| PDF DPI `-dpi` | 200 | PDF render resolution |
| review below `-review-below` | 0.8 | flag low-confidence fields |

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
