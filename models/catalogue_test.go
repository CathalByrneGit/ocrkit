package models

import (
	"strings"
	"testing"
)

func TestCatalogueWellFormed(t *testing.T) {
	seen := map[string]bool{}
	for _, e := range Catalogue() {
		if seen[e.ID] {
			t.Errorf("duplicate id %s", e.ID)
		}
		seen[e.ID] = true
		if e.Family == "" || e.Variant == "" || e.Languages == "" || e.Score == "" || e.Reviewed == "" {
			t.Errorf("%s: missing display fields", e.ID)
		}
		if e.Dict == nil && e.Config == nil {
			t.Errorf("%s: no characters", e.ID)
		}
		for _, r := range e.Files() {
			p, ok := knownFiles[r.Repo+"/"+r.Path]
			if !ok || p.Rev == "" || p.Size == 0 {
				t.Errorf("%s: %s not pinned", e.ID, r)
			}
			if strings.HasSuffix(r.Path, ".onnx") && len(p.SHA256) != 64 {
				t.Errorf("%s: %s has no sha256", e.ID, r)
			}
		}
	}
	for _, id := range []string{"ppocr-v3-english", "ppocr-v3-latin", "ppocr-v3-chinese", "ppocr-v3-korean", "ppocr-v3-eslav",
		"ppocr-v3-greek", "ppocr-v3-arabic", "ppocr-v3-hindi", "ppocr-v3-thai", "ppocr-v3-tamil", "ppocr-v3-telugu",
		"ppocr-v6-tiny", "ppocr-v6-small", "ppocr-v6-medium", "ppocr-v5-mobile", "ppocr-v5-server", "ppocr-v5-english", "ppocr-v5-latin"} {
		if !seen[id] {
			t.Errorf("missing %s", id)
		}
	}
}

func TestCatalogueOrderAndNames(t *testing.T) {
	c := Catalogue()
	if c[0].ID != DefaultModel || c[0].Name() != "PaddleOCR v3 · English" {
		t.Fatalf("first = %s %q", c[0].ID, c[0].Name())
	}
	e, _ := LookupEntry("ppocr-v6-small")
	if e.Name() != "PaddleOCR v6 · Small" || e.Size() != 21159378+150579+9880512 {
		t.Fatalf("%q %d", e.Name(), e.Size())
	}
}

// The v3 language packs keep their old IDs as aliases.
func TestCatalogueAliases(t *testing.T) {
	for alias, id := range map[string]string{"english": "ppocr-v3-english", "eslav": "ppocr-v3-eslav", "ppocr-v6-tiny": "ppocr-v6-tiny"} {
		e, ok := LookupEntry(alias)
		if !ok || e.ID != id {
			t.Errorf("LookupEntry(%q) = %q, %v; want %q", alias, e.ID, ok, id)
		}
	}
	if _, ok := LookupEntry("v6-tiny"); ok {
		t.Error("only v3 packs have aliases")
	}
}
