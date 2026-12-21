# Model catalogue Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace "search Hugging Face, assemble parts" with a built-in catalogue of reviewed models, each one choice with a Download button, across web, terminal UI, CLI and MCP.

**Architecture:** A catalogue of entries in `models/catalogue.go`, each a family + variant with a pinned recipe (line finder, reader, characters). The eleven packs become the "PaddleOCR v3" family. `Store.Sets()` emits catalogue entries as sets of kind `"catalogue"` ahead of installed ones, so every surface that already lists sets keeps working and gains family/variant/score. Pinned files carry their own revision. A review test, skipped by default, downloads every entry and guards its score.

**Tech Stack:** Go 1.27 (models, app, web, tui, mcp, cmd), Svelte 5 + kit-ui (web/ui, built into web/static and committed), GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-21-model-catalogue-design.md`

## Global Constraints

- Pack IDs stay valid model IDs: `english latin chinese korean eslav greek arabic hindi thai tamil telugu`. Default model stays `english`, downloading on first use.
- New IDs: `ppocr-v6-tiny`, `ppocr-v6-small`, `ppocr-v6-medium`, `ppocr-v5-mobile`, `ppocr-v5-server`, `ppocr-v5-english`, `ppocr-v5-latin`.
- Families shown as "PaddleOCR v3", "PaddleOCR v6", "PaddleOCR v5"; a set's display name is "Family · Variant" (e.g. "PaddleOCR v6 · Small", "PaddleOCR v3 · English").
- Nothing in UI, CLI help or errors for catalogue models mentions detectors, recognisers or character lists, except a "Details" disclosure / `models info`.
- Every catalogue file pinned with repo, revision, path, size; ONNX files also SHA-256.
- Search results and Hugging Face installs are labelled "not reviewed".
- `make embed`, saved settings naming a pack or installed set ID, and installed Hugging Face models keep working.
- `web/static` is rebuilt (`make web`) and committed whenever web/ui changes; CI fails otherwise.
- No model identifiers of the assistant in commits; commit trailers as the session requires.

## Review Focus

1. A user who installed `PaddlePaddle/PP-OCRv6_tiny_rec_onnx` from search before this change: it must not appear twice (catalogue + Other models), and Use on the catalogue entry must work with the files already cached. → Task 2 test `TestInstalledCatalogueReaderNotDuplicated`.
2. Removing one catalogue model whose line finder is shared with another downloaded one (all v3 packs share one; v5 Mobile/English/Latin share one) must keep the shared file. → Task 2 test `TestRemoveModelKeepsSharedFiles`.
3. Saved web settings / `-model` naming an installed set ID (`hf:owner/repo/path.onnx`) still resolve. → Task 2 test `TestResolveInstalledSetStillWorks`.
4. Offline mode with an undownloaded catalogue model: a clear "not downloaded (offline mode)" error naming the model, not a file path. → Task 2 test `TestResolveOfflineNotDownloaded`.
5. `-layout pleias` with nothing installed downloads the pinned table files on first use instead of failing; offline it still returns `ErrNoTableModel`. → Task 2 test `TestTableModelOfflineError`.

---

### Task 1: Catalogue entries with pinned files

**Files:**
- Create: `models/catalogue.go`, `models/catalogue_test.go`
- Modify: `models/packs.go` (knownFiles value type), `models/store.go` (`Fetch` uses per-file revision)

**Interfaces:**
- Produces:
  - `type Entry struct { ID, Family, Variant, Languages, Note, Score, Reviewed string; Det, Rec Ref; Dict, Config *Ref }` — `Reviewed` is the review date, e.g. "2026-12".
  - `func (e Entry) Name() string` → `Family + " · " + Variant`
  - `func (e Entry) Files() []Ref` → Det, Rec, then Dict/Config if set
  - `func (e Entry) Size() int64` → sum of pinned sizes
  - `func Catalogue() []Entry` — in display order: v3 (english first, then alphabetical), v6 tiny/small/medium, v5 mobile/server/english/latin
  - `func LookupEntry(id string) (Entry, bool)`
  - `type pinned struct { Rev string; hub.File }`; `knownFiles map[string]pinned` keyed `repo/path`
  - `Ref.Rev` filled for every catalogue file

- [ ] **Step 1: Write the failing tests** in `models/catalogue_test.go`

```go
func TestCatalogueWellFormed(t *testing.T) {
	seen := map[string]bool{}
	for _, e := range Catalogue() {
		if seen[e.ID] { t.Errorf("duplicate id %s", e.ID) }
		seen[e.ID] = true
		if e.Family == "" || e.Variant == "" || e.Languages == "" || e.Score == "" || e.Reviewed == "" {
			t.Errorf("%s: missing display fields", e.ID)
		}
		if e.Dict == nil && e.Config == nil { t.Errorf("%s: no characters", e.ID) }
		for _, r := range e.Files() {
			p, ok := knownFiles[r.Repo+"/"+r.Path]
			if !ok || p.Rev == "" || p.Size == 0 || r.Rev != p.Rev { t.Errorf("%s: %s not pinned", e.ID, r) }
			if strings.HasSuffix(r.Path, ".onnx") && len(p.SHA256) != 64 { t.Errorf("%s: %s has no sha256", e.ID, r) }
		}
	}
	for _, id := range []string{"english", "latin", "chinese", "korean", "eslav", "greek", "arabic", "hindi", "thai", "tamil", "telugu",
		"ppocr-v6-tiny", "ppocr-v6-small", "ppocr-v6-medium", "ppocr-v5-mobile", "ppocr-v5-server", "ppocr-v5-english", "ppocr-v5-latin"} {
		if !seen[id] { t.Errorf("missing %s", id) }
	}
}

func TestCatalogueOrderAndNames(t *testing.T) {
	c := Catalogue()
	if c[0].ID != "english" || c[0].Name() != "PaddleOCR v3 · English" { t.Fatalf("first = %s %q", c[0].ID, c[0].Name()) }
	e, _ := LookupEntry("ppocr-v6-small")
	if e.Name() != "PaddleOCR v6 · Small" || e.Size() != 21159378+150579+9880512 { t.Fatalf("%q %d", e.Name(), e.Size()) }
}
```

- [ ] **Step 2: Run** `go test ./models -run TestCatalogue` — expect FAIL (undefined: Catalogue).

- [ ] **Step 3: Implement.** In `packs.go` change `knownFiles` to `map[string]pinned`, all pack files at `packRevision`; pack `Ref`s get `Rev: packRevision`. In `catalogue.go` build v3 entries from `Packs()` (Variant = capitalised pack name, "Eslav" shown as "East Slavic"; Languages = `Covers`; Score "29/29" for english and latin (their December result), and "not scored: test pages are Latin script" for the other nine; Reviewed "2026-12"). Paddle entries: Det = `inference.onnx` of the det repo, Rec = `inference.onnx` of the rec repo, Config = `inference.yml` of the rec repo (characters are in it), pins below; Score "29/29", Reviewed "2026-12" (Task 3 recomputes). In `Store.Fetch`, when the file is pinned use `known.Rev` (not `packRevision`) and the pinned `hub.File`.

  | ID | Rec repo @rev (onnx size, sha256; yml size) | Det repo @rev (onnx size, sha256) |
  |---|---|---|
  | ppocr-v6-tiny | PP-OCRv6_tiny_rec_onnx @2612ab37152ae0a677521bae4e1e3d4fb4cf7c30 (4462639, 9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6; 55571) | PP-OCRv6_tiny_det_onnx @2ba1506c0380b8f0b03dd142459aac66d4421f6c (1780590, 193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8) |
  | ppocr-v6-small | PP-OCRv6_small_rec_onnx @b8f84f0b80c529de40b4fbb3544b84fa7233a513 (21159378, 5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634; 150579) | PP-OCRv6_small_det_onnx @28fe5895c24fd108c19eb3e8479f4ab385fbfc62 (9880512, d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e) |
  | ppocr-v6-medium | PP-OCRv6_medium_rec_onnx @50c7eacafc52fa7bcf4194e8cd08e46f8558504b (76554979, 9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba; 150580) | PP-OCRv6_medium_det_onnx @61323801669c338b7891481ec7bac61ce31b576a (62032837, eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1) |
  | ppocr-v5-mobile | PP-OCRv5_mobile_rec_onnx @ed152b8b495f84de93cda5709d768548a9127622 (16534782, da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092; 148345) | PP-OCRv5_mobile_det_onnx @e6f4fa85f00e168c862bc462aebca69eef9b3d3d (4826518, a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d) |
  | ppocr-v5-server | PP-OCRv5_server_rec_onnx @b70df217f4fd99d14f970bad092cebe7d74cc4d1 (84503027, d9dc333c9c7b042c6dffb8e33d72b6f65c9c1d463d0a3c2f78174fea55e94752; 148345) | PP-OCRv5_server_det_onnx @dcf248c4dcc064c6d030db241255f9e8fbc6733a (88116791, 10803475a591f7dc623e24670fb5752ec94d39a1f8cf069aac1b6f0ce19cfc85) |
  | ppocr-v5-english | en_PP-OCRv5_mobile_rec_onnx @3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b (7848423, b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f; 3964) | v5 mobile det (as above) |
  | ppocr-v5-latin | latin_PP-OCRv5_mobile_rec_onnx @89d3a50e2c27e2e7cceeab0e944c25c807d5db4f (8042023, 7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498; 6817) | v5 mobile det (as above) |

  All repos are under `PaddlePaddle/`. Languages: v6 "Chinese, English"; v5 mobile/server "Chinese, English, Japanese"; v5 english "English"; v5 latin "Latin-script languages". Notes: v6 tiny "fastest"; v6 medium, v5 server "slow on CPU".

  Also pin the table files (used in Task 2): `PleIAs/Pleias-OCR` @62cdc1b3e666d80e03c27183315808670ab22a9c `onnx/rel2.onnx` (12885483, 3a0e69631c3fb44501184973d342f6763ed8fdc559086bddb066831cdc0ae3e6), `onnx/rel2_gemb.npy` (3145856, 8620132021dd33788850520ab9b54341d448911060c74c13db1a0a376976685c).

- [ ] **Step 4: Run** `go test ./models` — expect PASS (existing pack tests included).
- [ ] **Step 5: Commit** "models: catalogue entries with pinned files".

### Task 2: The store speaks catalogue

**Files:**
- Modify: `models/sets.go`, `models/store.go`, `models/tables.go`
- Test: `models/catalogue_test.go`, `models/packs_test.go`, `models/sets_test.go`

**Interfaces:**
- Consumes: Task 1's `Entry`, `Catalogue`, `LookupEntry`, `knownFiles`.
- Produces:
  - `Set` gains `Family, Variant, Score, Note string` (json `family, variant, score, note`) and `Reviewed bool` (json `reviewed`); `Kind` is `"catalogue"` or `"installed"` (`"pack"` is gone). Catalogue sets: `Name` = `Entry.Name()`, `Covers` = Languages, `Size` = `Entry.Size()`, `Ready` = all files cached or embedded, `Compatible` true.
  - `func (s *Store) ModelReady(id string) (ok bool, where string)` — "cache" or "embedded"; replaces `PackStatus` (keep `PackStatus` as a thin wrapper for `vendor`/tests).
  - `func (s *Store) PullModel(id string) error` — fetches every file of the entry.
  - `func (s *Store) RemoveModel(id string) error` — removes the entry's cached files that no other *ready* catalogue entry uses and that aren't embedded; updates the manifest per repo; drops cached engines; errors "X is built into this binary" / "X is not downloaded". `RemovePack` becomes a wrapper.
  - `func (s *Store) Others() []*Installed` — `List()` minus repositories whose every file is a catalogue (or table) file.
  - `Resolve`: catalogue IDs first, then installed sets; unknown-model error says ``use a model from `ocrkit models list` ``. Offline + not downloaded → `fmt.Errorf("%s is not downloaded (offline mode): run ocrkit models pull %s", name, id)` from `Engine`.
  - `TableModel()` fetches the two pinned table files through `Fetch` (so they download on first use); offline and missing → `ErrNoTableModel`, whose text becomes "Pleias tables are not downloaded (offline mode): run ocrkit models pull pleias-tables". `PullModel("pleias-tables")` fetches them (a hidden pull target, not a catalogue entry).
  - `installedSets` skips a reader that is some catalogue entry's `Rec` (same repo and path).

- [ ] **Step 1: Write failing tests:** `TestSetsCatalogueFirst` (first set is `english`, kind "catalogue", name "PaddleOCR v3 · English", reviewed true; installed sets have reviewed false), `TestInstalledCatalogueReaderNotDuplicated` (fake-install `PaddlePaddle/PP-OCRv6_tiny_rec_onnx` with `inference.onnx` + `inference.yml` in the manifest and cache at pinned sizes → no installed set with that rec; `ppocr-v6-tiny` not ready until its det is cached too; `Others()` excludes the repo), `TestRemoveModelKeepsSharedFiles` (fake `ppocr-v5-english` and `ppocr-v5-latin` → remove english → v5 mobile det still cached, latin ready; remove latin → det gone), `TestResolveInstalledSetStillWorks` (an installed non-catalogue repo's set ID resolves to its files), `TestResolveOfflineNotDownloaded` (offline store, `Engine(Spec{Model:"ppocr-v6-small"})` error contains "PaddleOCR v6 · Small is not downloaded" and "ocrkit models pull ppocr-v6-small"), `TestTableModelOfflineError`. Generalise `fakePack` into `fakeEntry(t, s, id)` laying out every file of an entry at pinned size and recording it per repo.
- [ ] **Step 2: Run** `go test ./models` — expect the new tests to FAIL.
- [ ] **Step 3: Implement** the interfaces above. Keep `Packs()`/`LookupPack` for `vendor` and embed builds.
- [ ] **Step 4: Run** `go test -race ./models ./app` — expect PASS. Fix `app` callers of `PackStatus`/`Kind == "pack"` if any.
- [ ] **Step 5: Commit** "models: store lists, pulls and removes catalogue models".

### Task 3: Review test

**Files:**
- Create: `models/review_test.go`, `models/testdata/review/invoice.png`, `models/testdata/review/nested.png`, `models/testdata/review/expected.json`, `.github/workflows/review.yml`

**Interfaces:**
- Consumes: `Catalogue()`, `Store.Engine(Spec{Model: id})`. `app` can't be imported from `models` (cycle): decode each PNG, call `Engine.Process(img)` and join the result's line texts with spaces.

- [ ] **Step 1: Add test pages.** Copy `invoice.png` and `nested.png` from `/tmp/claude-0/s/350906293219/scratchpad/` (synthetic pages generated for the December check). `expected.json` maps file → strings, exactly:
  - invoice.png: `INV-2026-0042, 12/03/2026, 01/02/2027, Acme Widgets Ltd, 12 Harbour Road, Dublin, accounts@acme.example, Steel bracket, Hinge set, €120.00, €45.50, €165.50, €38.07, €203.57, Total Due`
  - nested.png: `INV-2026-118, 04/11/2026, Northwind Supplies Ltd, sales@northwind.example, Acme Ltd, 1 Main Street, Dublin D02 X285, billing@acme.example, Beta Warehousing, 9 Dock Road, Cork T12 AB34, +353 21 555 0101, Wall anchor pack, $125.50, $183.40`
  (14 and 15 strings: "12 Harbour Road, Dublin" is one string.) If the scratchpad files are gone, regenerate with the HTML in the spec's December check (`mkinv.js`/`mknested.js` in the scratchpad) or new synthetic pages, and update expected strings.
- [ ] **Step 2: Write `TestCatalogueReview`**: skip unless `OCRKIT_REVIEW=1`; store dir from `OCRKIT_MODELS` else `t.TempDir()`; for each entry whose `Score` has the form `N/M`, read both pages with default `ocr.Options`, whitespace-normalise, count hits; `t.Logf` a row `id  hits/total  seconds  misses`; `t.Errorf` if hits < N. Entries whose Score isn't `N/M` are logged, not checked.
- [ ] **Step 3: Run** `OCRKIT_REVIEW=1 OCRKIT_MODELS=<cache> go test ./models -run TestCatalogueReview -v -timeout 60m`. Update each entry's `Score` to what it reads; remove any Paddle entry that reads clearly worse than its siblings (note it in the commit). Record the v3 non-Latin packs as not scored by these pages.
- [ ] **Step 4: Add `review.yml`**: `workflow_dispatch` only; setup-go from go.mod; `OCRKIT_REVIEW=1 go test ./models -run TestCatalogueReview -v -timeout 60m`.
- [ ] **Step 5: Run** `go test ./models` (without the env) — review test SKIPs, others PASS. **Commit** "models: review test for catalogue entries".

### Task 4: Command line and MCP

**Files:**
- Modify: `cmd/ocrkit/main.go`, `mcp/mcp.go`, `models/known.go` (delete), `models/known_test.go` (delete)
- Test: `mcp/mcp_test.go`

**Interfaces:**
- Consumes: `Catalogue`, `ModelReady`, `PullModel`, `RemoveModel`, `Others`, `Store.Sets`.

- [ ] **Step 1: Failing MCP test** `TestListModelsReviewed`: `list_models` JSON has `models[0].id == "english"`, `reviewed == true`, `family == "PaddleOCR v3"`.
- [ ] **Step 2: Implement CLI:**
  - `models list`: header `MODEL (-model)\tNAME\tLANGUAGES\tSIZE\tREAD RIGHT\tSTATUS` — one row per entry, status "downloaded", "built in" or "not downloaded"; then, if any, `\nOTHER MODELS (not reviewed)` with today's installed-set columns; then `reviewed: strings read right on two test invoices; see README` and the cache line.
  - `models pull <id>...` (default `english`) via `PullModel`, printing "<Name>: ready"; unknown id error lists `ocrkit models list`.
  - `models rm <id|owner/repo>`: catalogue id → `RemoveModel`, else `Remove(repo)`.
  - `models known`: prints `'models known' is now 'models list'` to stderr, then runs list.
  - `models install`: after the summary print `not reviewed: results may vary; reviewed models: ocrkit models list`.
  - usage text: `-model english  a model from ocrkit models list (default english)`; `models list  reviewed models, then other installed models`; `models pull <model>...  download models`.
  - Remove `KnownModels`, `KnownChecked` and their uses.
- [ ] **Step 3: MCP:** `list_models` returns `store.Sets()` (now carrying reviewed/family/variant/score); `model` description: "OCR model id from list_models (default english); reviewed models first".
- [ ] **Step 4: Run** `go build ./... && go test ./mcp ./cmd/... && go run ./cmd/ocrkit models list` — expect PASS and the table printed.
- [ ] **Step 5: Commit** "cli, mcp: catalogue models".

### Task 5: Web UI

**Files:**
- Modify: `web/server.go`, `web/ui/src/api.ts`, `web/ui/src/ModelsView.svelte`, `web/ui/src/ModelPicker.svelte`, `web/ui/src/HubView.svelte`, `web/ui/src/AdvancedSettings.svelte`, `web/static/**` (rebuilt)

**Interfaces:**
- Consumes: Task 2 store API.
- Produces: `GET /api/models` → `{sets, others: Others(), choices, dir}` (drop `packs`, `known`, `known_checked`, `installed`); `POST /api/models/pull` body `{id}` (also accepts legacy `{lang}`); `DELETE /api/models/catalogue?id=` (keep `DELETE /api/models/pack?lang=` as alias). `ModelSet` TS type gains `family, variant, score, note, reviewed`; `kind: "catalogue" | "installed"`.

- [ ] **Step 1: Server** handlers as above; `go test ./web` PASS (add a handler test `TestModelsAPIShape` asserting `sets[0].kind == "catalogue"` and absence of `known`).
- [ ] **Step 2: Models page** (`ModelsView`): card "Models" with meta "reviewed: run fully in ocrkit, checked on test pages". One row per family: family name, a variant `SelectDropdown` (variants of that family; defaults to the in-use or first downloaded variant, else first), languages, size, score, then ✓/Use/Remove or Download (busy while pulling). A `Disclosure` "Details" per row lists the variant's files (repo/path, size). Under the card: button "Search Hugging Face…" (navigates to `#hub`). Card "Other models (not reviewed)" from `others`, as today's "From Hugging Face" card; its empty state says installs from search appear here.
- [ ] **Step 3: Process page picker** (`ModelPicker`): options are catalogue sets first (label `Name · Languages`, plus `(N MB download)` when not ready; trigger label `Name`), then installed sets labelled `repo-tail · not reviewed`. "Override parts" renders only when the current set's kind is `"installed"` or an override is already set.
- [ ] **Step 4: Hub tab** (`HubView`): remove the Known/Results segmented control, known groups and pattern preselect; the page is search + results + file picker. Add a line under the search bar: "Results are not reviewed: they may not run, or read well. Reviewed models are on the Models page." Empty state before a search: "Search Hugging Face for ONNX OCR models."
- [ ] **Step 5: Tables help** (`AdvancedSettings`): "Pleias rebuilds tables with a structure model: better on wrapped cells and spanning headers, a little slower. Downloads 16 MB on first use."
- [ ] **Step 6: Run** `make web` (svelte-check 0 errors, build) and `go test ./web`. Drive it: `go run ./cmd/ocrkit serve`, then with Playwright: Models page shows three families; Download on PaddleOCR v6 · Tiny completes and shows ✓; Use then processing `models/testdata/review/invoice.png` returns text containing "INV-2026-0042"; Hub tab has no "Known to work". Stop only the server you started.
- [ ] **Step 7: Commit** "web: catalogue models page, simpler picker, search-only hub" including `web/static`.

### Task 6: Terminal UI

**Files:**
- Modify: `tui/tui.go`, `tui/view.go`

- [ ] **Step 1:** Model list groups by kind with headers "Models" and "Other models (not reviewed)"; catalogue rows show `Name`, languages, size and a downloaded mark; pull/remove keys call `PullModel`/`RemoveModel` (replacing pack calls). Describe-panel parts (det/rec/dict) shown only for installed models.
- [ ] **Step 2: Run** `go build ./... && go vet ./tui`; run `go run ./cmd/ocrkit tui models/testdata/review/invoice.png` under `script -qc` or a pty for a smoke check that it starts and the model list renders "PaddleOCR v3 · English".
- [ ] **Step 3: Commit** "tui: catalogue models".

### Task 7: Docs and screenshots

**Files:**
- Modify: `README.md`, `docs/screenshots/web-hub.png`, `docs/screenshots/` Models screenshot if present

- [ ] **Step 1:** README: replace "Known to work" with "Reviewed models": what reviewed means (runs fully in ocrkit, pure Go; checked on test pages; `OCRKIT_REVIEW=1 go test ./models -run TestCatalogueReview`), the table of entries (ID, model, languages, size, read right), how to add one (entry + passing review test). Update the intro sentence, the command examples (`ocrkit models list`, `-model ppocr-v6-small`), the Tables section (downloads on first use), and the `-model` flag row.
- [ ] **Step 2:** Retake the Models and Hub screenshots at deviceScaleFactor 2 with the server running.
- [ ] **Step 3: Run** `gofmt -l . ; go vet ./... ; go test -race ./...` and `git status --porcelain web/static` after `make web` — all clean.
- [ ] **Step 4: Commit** "docs: reviewed models" and push the branch.
