# Model catalogue: reviewed models, one choice each

## Intent

Today ocrkit presents Hugging Face search as the normal way to get models, and
shows every model as its parts: a line finder ("detector"), a text reader
("recogniser") and a character list. Someone who hears "Paddle released v6"
should be able to pick "PaddleOCR v6" and go, without knowing what det or rec
mean, the way they would with Paddle's or Pleias's own tools.

The catalogue is a list, written into ocrkit, of models that **run fully in
ocrkit, in pure Go, and have been checked to read well with this version**.
Each entry is one choice with a Download button. Nothing is bundled in the
binary; entries download on demand. Searching Hugging Face stays available,
behind its own button, and what it finds is labelled as not reviewed.

Adding to the catalogue is a code change: an entry plus a passing review test,
shipped in the next release (a tag; the release workflow does the rest).

## Goals

- One list of reviewed models, each a single choice by name, with size,
  languages, score and a one-line note, and Download / Use / Remove.
- A family can have variants (sizes or languages) chosen next to the name:
  "PaddleOCR v6 · Small", "PaddleOCR v3 · Greek".
- Each entry pins exactly what it downloads (repository, revision, files,
  sizes, SHA-256), so a listed model behaves the same for everyone.
- A repeatable review test downloads every entry, reads the test pages and
  fails if an entry reads fewer strings than its recorded score.
- Hugging Face search moves behind a "Search Hugging Face…" button; models
  installed from it appear under "Other models", marked not reviewed. Only
  those keep the per-part controls ("Override parts").
- The same model in every surface: web UI, terminal UI, command line, MCP.

## Non-goals

- Running Pleias-OCR's own engine. That is the next project. Until it lands,
  Pleias's table model stays where it is (the Tables setting with its own
  download), and no "Pleias-OCR" catalogue entry exists.
- A catalogue fetched from the internet, or updated between releases.
- Pleias-OCR-Extended's extras (sheet music, ancient scripts).
- Changing how OCR itself runs: the pipeline, settings and outputs stay.

## Anti-goals

- The catalogue lists anything that has not passed the review test with this
  version of ocrkit.
- Using a catalogue model requires knowing about detectors, recognisers or
  character lists, anywhere: UI, CLI help, errors.
- Breaking what works today: `-model english` (and the other pack names),
  saved web settings naming a pack or an installed set, `make embed`, the
  default "english" model downloading on first use, installed Hugging Face
  models.

## Approaches

- **A. The list lives in ocrkit's code (chosen).** Entries are Go values with
  pinned files; a test proves each one. A version of ocrkit lists exactly the
  models it can run, because "works in Go" is a property of the code version.
- **B. A list fetched from GitHub.** New reviews appear without upgrading,
  but entries that need new code (as Pleias will) need version markers, and it
  needs the network and an offline fallback. Too much machinery for a list
  that changes a few times a year.
- **C. Both.** B's problems plus two lists that can disagree.

The user chose A.

## Design

### What an entry is

A catalogue entry (a "model" to the user) has:

- `ID`: what `-model` takes. Pack entries keep their current IDs (`english`,
  `latin`, `chinese`, ...), so nothing that names a pack breaks. New entries
  use short lowercase IDs, e.g. `ppocr-v6-small`, `ppocr-v5-mobile`.
- `Family` and `Variant`, for display and grouping: family "PaddleOCR v6",
  variant "Small". A family is shown as one row with a variant picker.
- `Languages` (one line), `Note` (one line, e.g. "fastest", "slow on CPU").
- `Score`: strings read right in the review set, e.g. "29/29", and the date
  of review. Written by hand from the review test's output.
- The recipe: a line finder, a reader and its character list or config, each a
  pinned file reference (repository, revision, path, size, SHA-256). Parts may
  come from different repositories (Paddle publishes each part as its own
  repository). Never shown to the user except in an "Details" disclosure.

The eleven built-in language packs become the "PaddleOCR v3" family, one
variant per language, recipes unchanged.

### First entries

Carried over from today's "Known to work" list, re-checked as recipes. Each is
listed only if it passes the review test at its pinned recipe:

| Family | Variants | Line finder | Notes |
|---|---|---|---|
| PaddleOCR v3 | the 11 language packs | PP-OCRv3 (as today) | the default, `english` |
| PaddleOCR v6 | Tiny, Small, Medium | PP-OCRv6 detector of the same size | Chinese and English |
| PaddleOCR v5 | Mobile, Server, English, Latin | PP-OCRv5 mobile detector (server detector for Server) | |

The docTR CRNN readers are left out of the first catalogue: they read word by
word, scored lower, and pair with another project's line finder. They remain
available through search. (Builder's call to revisit.)

Recipes must be pinned to the revision checked. Scores are recomputed by the
review test, since pairing a reader with its own family's line finder changes
results from the December check (which used the default line finder).

### The review test

- Committed test pages and expected strings under `models/testdata/review/`:
  the two invoices used in December (`invoice.png`, 14 strings; `nested.png`,
  15 strings), generated synthetic pages, plus the string list.
- `go test ./models -run TestCatalogue` with `OCRKIT_REVIEW=1` downloads each
  entry (into `OCRKIT_MODELS` if set), reads each page with default settings,
  and counts expected strings found in the text output (whitespace
  normalised). It fails if any entry reads fewer than its recorded score, and
  prints a table of entry, score, seconds and misses, to paste into the entry.
- Without `OCRKIT_REVIEW` it is skipped, so normal CI stays fast. A manual
  GitHub workflow (`workflow_dispatch`) runs it.
- There is no fixed bar for joining: reviewing an entry means a person looked
  at its output and judged it reads well; the recorded score then guards it
  against regressions. *(Decided here.)*
- A normal, always-run unit test checks the catalogue is well formed: unique
  IDs, every file pinned with size and SHA-256, every entry has a score.

### Web UI

**Models page** becomes:

```
Models                                          reviewed for ocrkit 0.2
  PaddleOCR v3   [English ▾]  English             8 MB  29/29  ✓  in use
  PaddleOCR v6   [Small ▾]    Chinese, English   31 MB  29/29     [Download]
  PaddleOCR v5   [Mobile ▾]   Chinese, English…  22 MB  29/29     [Download]
                                                 [Search Hugging Face…]
Other models (not reviewed)                      2 installed      ▸
```

- A downloaded variant shows ✓, Use and Remove; others show Download (with
  progress). Use makes it the Process page's model.
- "Details" on a row lists the pinned files, for the curious.
- "Other models" lists Hugging Face installs as today's "From Hugging Face"
  card does, with a "not reviewed" note.
- "Search Hugging Face…" opens the existing search tab.

**Hugging Face tab**: the "Known to work" pane and its Read text / Find lines /
Find tables groups are removed. It is search only, and the header says that
results are not reviewed and may not run or read well. The Pleias table model
keeps a way in until the port: the Tables setting's existing install hint.

**Process page, Model**: one dropdown. Catalogue models first (family and
variant, e.g. "PaddleOCR v6 · Small"), not-yet-downloaded ones marked
"downloads on first use"; then an "Other models" group. "Override parts" is
shown only when an Other model is selected.

### Terminal UI

The model picker lists catalogue models then other models, same labels as the
web. Override controls, if any, only for other models.

### Command line

- `ocrkit models list`: the catalogue (ID, model, languages, size, score,
  downloaded or not), then other installed models under "Other models (not
  reviewed)".
- `ocrkit models pull <id>...`: download catalogue models (today it takes pack
  names, which stay valid IDs).
- `ocrkit models rm <id|owner/repo>`: remove a catalogue model or an install.
- `ocrkit models known`: kept as an alias of `list` for one release, printing
  a line that says so.
- `search`, `files`, `install`, `check`, `info`, `vendor`: unchanged;
  `install` prints that the model is not reviewed.
- `-model <id>` takes catalogue IDs, other-model set IDs as today, and pack
  names. Help text says "a model from `ocrkit models list`".

### MCP

`list_models` returns catalogue models (with `reviewed: true`, family,
variant, languages, score, downloaded) and other models (`reviewed: false`).
The `model` property's description names catalogue IDs.

### Code shape

- A `models/catalogue.go` holds the entries; the pack table becomes catalogue
  data, keeping `Packs()`/`LookupPack` working for `vendor` and embed builds
  or replacing them where callers can move.
- `Spec.Model` resolution looks up catalogue IDs first, then sets as today.
- Downloads go through the store's existing verified fetch (size and SHA-256
  checks). Today every pinned file is assumed to be at the language packs'
  revision (`knownFiles` + `packRevision` in `Store.Fetch`); pinned files need
  their own revision.
- The cache is keyed by repository and path, not revision. If someone has
  installed a catalogue model's repository from search, the cached file may
  differ from the pin; the size (and, on download, SHA-256) check decides,
  and the pinned file wins. *(Builder's call, decided here.)*
- An Other model whose reader is a catalogue model's reader is not listed
  twice: it is hidden from Other models, as installed pack files are hidden
  today (`installedSets`). *(Decided here.)*
- `KnownModels`/`KnownChecked` are removed once nothing uses them.

## Left to the builder

- Exact IDs, variant labels and notes, within the rules above.
- Whether pack data moves into the catalogue or the catalogue refers to it.
- Layout details of the Models page and picker, following the existing kit-ui
  components and the screenshot style of the README.
- README: replace "Known to work" with the catalogue table and a line on how
  entries are reviewed; update screenshots of the Models and Hub views.
