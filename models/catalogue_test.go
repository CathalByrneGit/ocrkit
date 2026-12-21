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
	for _, id := range []string{"english", "latin", "chinese", "korean", "eslav", "greek", "arabic", "hindi", "thai", "tamil", "telugu",
		"ppocr-v6-tiny", "ppocr-v6-small", "ppocr-v6-medium", "ppocr-v5-mobile", "ppocr-v5-server", "ppocr-v5-english", "ppocr-v5-latin"} {
		if !seen[id] {
			t.Errorf("missing %s", id)
		}
	}
}

func TestCatalogueOrderAndNames(t *testing.T) {
	c := Catalogue()
	if c[0].ID != "english" || c[0].Name() != "PaddleOCR v3 · English" {
		t.Fatalf("first = %s %q", c[0].ID, c[0].Name())
	}
	e, _ := LookupEntry("ppocr-v6-small")
	if e.Name() != "PaddleOCR v6 · Small" || e.Size() != 21159378+150579+9880512 {
		t.Fatalf("%q %d", e.Name(), e.Size())
	}
}
