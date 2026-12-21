package pleias

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func writeBundle(t *testing.T, models ...string) string {
	t.Helper()
	dir := t.TempDir()
	man := `{"name": "pleias-ocr", "models": {"det": "det.onnx", "rec_hw_latin": "rec_hw_latin.onnx"},
	"configs": {"vocabs": "vocabs.json"},
	"defaults": {"det_canvas": [1024, 768], "orient2_thr": 0.9, "rel_emb_dim": 192, "det_thr": 0.5}}`
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(man), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "vocabs.json"), []byte(`{"base": ["a", "b"]}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, m := range models {
		if err := os.WriteFile(filepath.Join(dir, m), []byte("x"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestOpenBundleManifest(t *testing.T) {
	b, err := OpenBundle(writeBundle(t, "det.onnx"))
	if err != nil {
		t.Fatal(err)
	}
	if b.Cfg.DetCanvas != [2]int{1024, 768} || b.Cfg.Orient2Thr != 0.9 || b.Cfg.RelEmbDim != 192 {
		t.Errorf("config %+v", b.Cfg)
	}
	if b.Cfg.DetDenseThr != 0.60 || b.Cfg.RecPix != 8192 || !b.Cfg.NormDarkMicrofilm {
		t.Errorf("fallbacks not applied: %+v", b.Cfg)
	}
	if b.Name != "pleias-ocr" || len(b.Vocabs["base"]) != 2 {
		t.Errorf("name %q vocabs %v", b.Name, b.Vocabs)
	}
	if !b.Has("det") || b.Has("rec_hw_latin") || b.Has("nope") {
		t.Errorf("Has: det %v rec_hw_latin %v", b.Has("det"), b.Has("rec_hw_latin"))
	}
}

func TestOpenBundleParentDir(t *testing.T) {
	dir := writeBundle(t)
	parent := t.TempDir()
	if err := os.Rename(dir, filepath.Join(parent, "onnx")); err != nil {
		t.Fatal(err)
	}
	if _, err := OpenBundle(parent); err != nil {
		t.Fatal(err)
	}
}

func TestOpenBundleMissing(t *testing.T) {
	_, err := OpenBundle(t.TempDir())
	if err == nil || !strings.Contains(err.Error(), "manifest.json") {
		t.Fatalf("err = %v", err)
	}
}
