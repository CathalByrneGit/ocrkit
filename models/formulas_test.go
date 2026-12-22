package models

import (
	"encoding/json"
	"io/fs"
	"strings"
	"testing"
	"testing/fstest"
)

const goodFormula = `{
  "schema": 2,
  "id": "ppocr-test",
  "version": "1.2.3",
  "license": "Apache-2.0",
  "repository": "Owner/rec_repo",
  "revision": "0123456789abcdef0123456789abcdef01234567",
  "pipeline": "paddle-page-v1",
  "display": {"family": "Test", "variant": "One"},
  "artifacts": {
    "network": {"path": "inference.onnx", "sha256": "` + sha64 + `", "size": 10},
    "config": {"path": "dict.txt", "sha256": "` + sha64 + `", "size": 2},
    "detector": {"repository": "Owner/det_repo", "revision": "89abcdef0123456789abcdef0123456789abcdef",
                 "path": "det/inference.onnx", "sha256": "` + sha64 + `", "size": 5}
  },
  "presets": {"default": {"threshold": 0.5}, "strict": {"threshold": 0.9}}
}`

const sha64 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

func TestParseFormula(t *testing.T) {
	f, err := ParseFormula("formulas/ppocr-test.json", []byte(goodFormula))
	if err != nil {
		t.Fatal(err)
	}
	if f.Display.Family != "Test" || f.Presets["strict"].Threshold != 0.9 || f.Artifacts["config"].Size != 2 {
		t.Fatalf("parsed %+v", f)
	}
	if r := f.Ref("detector"); r.Repo != "Owner/det_repo" || r.Path != "det/inference.onnx" {
		t.Fatalf("detector ref %+v", r)
	}
	if r := f.Ref("network"); r.Repo != "Owner/rec_repo" {
		t.Fatalf("network ref %+v", r)
	}
}

// Each case changes the good formula in one way the contract forbids.
func TestParseFormulaRejects(t *testing.T) {
	cases := map[string]func(s string) string{
		"duplicate key": func(s string) string {
			return strings.Replace(s, `"license": "Apache-2.0",`, `"license": "Apache-2.0", "license": "MIT",`, 1)
		},
		"unknown field":       func(s string) string { return strings.Replace(s, `"schema": 2,`, `"schema": 2, "command": "x",`, 1) },
		"schema 3":            func(s string) string { return strings.Replace(s, `"schema": 2`, `"schema": 3`, 1) },
		"display in schema 1": func(s string) string { return strings.Replace(s, `"schema": 2`, `"schema": 1`, 1) },
		"unknown display field": func(s string) string {
			return strings.Replace(s, `"variant": "One"`, `"variant": "One", "colour": "red"`, 1)
		},
		"display without family": func(s string) string { return strings.Replace(s, `"family": "Test", `, ``, 1) },
		"bad id":                 func(s string) string { return strings.Replace(s, `"id": "ppocr-test"`, `"id": "../test"`, 1) },
		"bad version":            func(s string) string { return strings.Replace(s, `"1.2.3"`, `"1.2"`, 1) },
		"short revision": func(s string) string {
			return strings.Replace(s, `"0123456789abcdef0123456789abcdef01234567"`, `"0123456"`, 1)
		},
		"path escapes":    func(s string) string { return strings.Replace(s, `"inference.onnx"`, `"../inference.onnx"`, 1) },
		"bad extension":   func(s string) string { return strings.Replace(s, `"inference.onnx"`, `"inference.sh"`, 1) },
		"bad sha256":      func(s string) string { return strings.Replace(s, sha64, "abc", 1) },
		"negative size":   func(s string) string { return strings.Replace(s, `"size": 10`, `"size": -1`, 1) },
		"fractional size": func(s string) string { return strings.Replace(s, `"size": 10`, `"size": 1.5`, 1) },
		"missing role": func(s string) string {
			return strings.Replace(s, `"config": {"path": "dict.txt", "sha256": "`+sha64+`", "size": 2},`, ``, 1)
		},
		"json config": func(s string) string { return strings.Replace(s, `"dict.txt"`, `"dict.json"`, 1) },
		"detector no rev": func(s string) string {
			return strings.Replace(s, `"revision": "89abcdef0123456789abcdef0123456789abcdef",`, ``, 1)
		},
		"no default":  func(s string) string { return strings.Replace(s, `"default"`, `"loose"`, 1) },
		"threshold 1": func(s string) string { return strings.Replace(s, `0.9`, `1`, 1) },
		"preset extra key": func(s string) string {
			return strings.Replace(s, `{"threshold": 0.5}`, `{"threshold": 0.5, "x": 1}`, 1)
		},
		"trailing data": func(s string) string { return s + "{}" },
	}
	for name, mutate := range cases {
		bad := mutate(goodFormula)
		if bad == goodFormula {
			t.Fatalf("%s: mutation did not apply", name)
		}
		if _, err := ParseFormula("formulas/ppocr-test.json", []byte(bad)); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
	if _, err := ParseFormula("formulas/other.json", []byte(goodFormula)); err == nil {
		t.Error("file name not matching the id: accepted")
	}
}

func snapshotFS(formulas map[string]string, verification string) fstest.MapFS {
	m := fstest.MapFS{"verification/ocrkit.json": {Data: []byte(verification)}}
	for id, s := range formulas {
		m["formulas/"+id+".json"] = &fstest.MapFile{Data: []byte(s)}
	}
	return m
}

func TestReadSnapshotConflictingPins(t *testing.T) {
	rename := func(s string) string { return strings.Replace(s, `"ppocr-test"`, `"ppocr-other"`, 1) }
	detRev := `"89abcdef0123456789abcdef0123456789abcdef"`
	otherRev := `"fedcba9876543210fedcba9876543210fedcba98"`
	detPin := `"path": "det/inference.onnx", "sha256": "` + sha64 + `", "size": 5`

	// The same file (hash and size) at another revision is the same bytes.
	same := rename(strings.Replace(goodFormula, detRev, otherRev, 1))
	if _, err := ReadSnapshot(snapshotFS(map[string]string{"ppocr-test": goodFormula, "ppocr-other": same}, `{}`), "test"); err != nil {
		t.Fatalf("one file pinned at two revisions with one hash: %v", err)
	}
	for name, other := range map[string]string{
		"hash": rename(strings.Replace(goodFormula, detPin, `"path": "det/inference.onnx", "sha256": "`+strings.Repeat("b", 64)+`", "size": 5`, 1)),
		"size": rename(strings.Replace(goodFormula, detPin, `"path": "det/inference.onnx", "sha256": "`+sha64+`", "size": 6`, 1)),
	} {
		fsys := snapshotFS(map[string]string{"ppocr-test": goodFormula, "ppocr-other": other}, `{}`)
		if _, err := ReadSnapshot(fsys, "test"); err == nil || !strings.Contains(err.Error(), "pinned differently") {
			t.Errorf("one path with another %s: err = %v", name, err)
		}
	}
}

func TestParseVerification(t *testing.T) {
	v, err := ParseVerification([]byte(`{"a": {"version": "0.1.0", "date": "2026-12", "score": "29/29"},
		"b": {"version": "0.1.0", "date": "2026-12-21", "score": null, "note": "Not Latin."}}`))
	if err != nil || v["a"].Score != "29/29" || v["b"].Score != "" || v["b"].Note != "Not Latin." {
		t.Fatalf("%+v %v", v, err)
	}
	for _, bad := range []string{
		`{"a": {"version": "0.1.0", "date": "2026-12", "score": "most"}}`,
		`{"a": {"version": "0.1.0", "date": "December", "score": null}}`,
		`{"a": {"version": "0.1.0", "date": "2026-12"}}`,
		`{"a": {"version": "0.1.0", "date": "2026-12", "score": null, "by": "me"}}`,
		`{"A": {"version": "0.1.0", "date": "2026-12", "score": null}}`,
	} {
		if _, err := ParseVerification([]byte(bad)); err == nil {
			t.Errorf("accepted %s", bad)
		}
	}
}

// A model is offered only if ocrkit runs its pipeline and has reviewed its
// current version.
func TestUseSnapshotOffersReviewedOnly(t *testing.T) {
	sub, _ := fs.Sub(builtinCatalogue, "catalogue")
	base, err := ReadSnapshot(sub, "test")
	if err != nil {
		t.Fatal(err)
	}
	defer UseSnapshot(snapshot)
	// a reviewed formula whose version moved on, and one never reviewed
	moved := *base.Formulas["ppocr-v6-tiny"]
	moved.Version = "9.9.9"
	base.Formulas["ppocr-v6-tiny"] = &moved
	delete(base.Verified, "ppocr-v6-small")
	future := *base.Formulas["ppocr-v6-medium"]
	future.ID, future.Pipeline = "future-model", "future-pipeline-v1"
	base.Formulas["future-model"] = &future
	base.Verified["future-model"] = base.Verified["ppocr-v6-medium"]
	if err := UseSnapshot(base); err != nil {
		t.Fatal(err)
	}
	for _, id := range []string{"ppocr-v6-tiny", "ppocr-v6-small", "future-model"} {
		if _, ok := LookupEntry(id); ok {
			t.Errorf("%s offered", id)
		}
	}
	if _, ok := LookupEntry("ppocr-v6-medium"); !ok {
		t.Error("ppocr-v6-medium not offered")
	}
}

// The built-in snapshot is valid, and every file ocrkit runs is pinned
// with its size and hash.
func TestBuiltinSnapshot(t *testing.T) {
	if !strings.HasPrefix(CatalogueSource(), "built in, ocr-formulas ") {
		t.Fatalf("source %q", CatalogueSource())
	}
	for _, e := range Catalogue() {
		if e.Pipeline != "paddle-page-v1" || e.Version == "" || e.Thresholds["default"] <= 0 {
			t.Errorf("%s: %+v", e.ID, e)
		}
		for _, r := range e.Files() {
			p := knownFiles[r.Repo+"/"+r.Path]
			if p.Size == 0 || len(p.SHA256) != 64 || len(p.Rev) != 40 {
				t.Errorf("%s: %s pinned as %+v", e.ID, r, p)
			}
		}
	}
	if len(tableRefs()) != 2 {
		t.Fatalf("table files %v", tableRefs())
	}
	var src map[string]any
	b, _ := fs.ReadFile(builtinCatalogue, "catalogue/verification/ocrkit.json")
	if json.Unmarshal(b, &src) != nil || len(src) != len(Catalogue()) {
		t.Errorf("verification lists %d models, catalogue offers %d", len(src), len(Catalogue()))
	}
}

// Only paddle-page-v1's detector carries its own repository and revision;
// another pipeline may name an artifact "detector" without them.
func TestParseFormulaDetectorRepository(t *testing.T) {
	other := `{"schema": 2, "id": "page-test", "version": "0.1.0", "license": "MIT",
  "repository": "Owner/repo", "revision": "0123456789abcdef0123456789abcdef01234567",
  "pipeline": "future-page-v1",
  "artifacts": {"detector": {"path": "onnx/det.onnx", "sha256": "` + sha64 + `", "size": 3}},
  "presets": {"default": {"threshold": 0.8}}}`
	if _, err := ParseFormula("page-test.json", []byte(other)); err != nil {
		t.Fatalf("another pipeline's detector: %v", err)
	}
	withRepo := strings.Replace(other, `"detector": {`, `"detector": {"repository": "Owner/det", "revision": "89abcdef0123456789abcdef0123456789abcdef", `, 1)
	if _, err := ParseFormula("page-test.json", []byte(withRepo)); err == nil {
		t.Fatal("accepted an artifact repository outside paddle-page-v1's detector")
	}
}
