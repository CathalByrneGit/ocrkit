package models

import (
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// fakeReader swaps in a formula for id whose files hold body.
func fakeReader(t *testing.T, id, body string) {
	t.Helper()
	old := snapshot.Formulas[id]
	if old == nil {
		t.Fatalf("no built-in formula %s", id)
	}
	t.Cleanup(func() { snapshot.Formulas[id] = old })
	sum := sha256.Sum256([]byte(body))
	f := *old
	f.Artifacts = map[string]Artifact{}
	for role, a := range old.Artifacts {
		a.SHA256, a.Size = hex.EncodeToString(sum[:]), 0
		f.Artifacts[role] = a
	}
	snapshot.Formulas[id] = &f
}

// Every reader ocrkit names is in the built-in catalogue with its pipeline.
func TestPleiasReadersInCatalogue(t *testing.T) {
	for _, r := range Readers {
		if r.ID == OcriaID {
			continue // TestOcriaFiles
		}
		if r.Lock != "" {
			files, err := lockedFiles(r.Lock)
			if err != nil || len(files.artifacts) < 15 {
				t.Errorf("%s: %v", r.ID, err)
			}
			continue
		}
		f := snapshot.Formulas[r.ID]
		if f == nil || f.Pipeline != r.Pipeline {
			t.Errorf("%s: %+v", r.ID, f)
		}
	}
}

func TestPleiasDir(t *testing.T) {
	const id = "pleias-math-line"
	fakeReader(t, id, "weights")
	s := &Store{Dir: t.TempDir(), Offline: true}
	if _, err := s.ReaderDir(id); err == nil || !strings.Contains(err.Error(), "ocrkit models pull "+id) {
		t.Fatalf("offline: %v", err)
	}
	gets := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gets++
		w.Write([]byte("weights"))
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	s.Offline = false
	dir, err := s.ReaderDir(id)
	if err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dir, "math1d_v2_enc.onnx")
	if b, _ := os.ReadFile(f); string(b) != "weights" || gets != 4 {
		t.Fatalf("%q after %d downloads", b, gets)
	}
	// A damaged cached file is fetched again; good ones are not.
	os.WriteFile(f, []byte("damaged"), 0o644)
	if _, err := s.ReaderDir(id); err != nil || gets != 5 {
		t.Fatalf("%v, %d downloads", err, gets)
	}
	if _, err := s.ReaderDir("pleias-auto"); err == nil {
		t.Fatal("accepted a profile ocrkit does not run")
	}
}

// The whole-document profile takes the models and configs of its lock, not
// the upstream Python beside them.
func TestPleiasDocumentLock(t *testing.T) {
	ext, err := lockedFiles("pleias-extended-document")
	if err != nil {
		t.Fatal(err)
	}
	n := 0
	for _, a := range ext.artifacts {
		if strings.HasPrefix(a.Path, "onnx/rec_hw_") {
			n++
		}
	}
	if n != 4 {
		t.Errorf("%d handwriting readers", n)
	}
	l, err := lockedFiles("pleias-document")
	if err != nil {
		t.Fatal(err)
	}
	have := map[string]bool{}
	for _, a := range l.artifacts {
		if !strings.HasPrefix(a.Path, "onnx/") || a.SHA256 == "" || a.Size == 0 {
			t.Errorf("%+v", a)
		}
		have[a.Path] = true
	}
	for _, p := range []string{"onnx/math1d_v2_enc.onnx", "onnx/linenet_v4.onnx", "onnx/rec_hw_latin.onnx", "onnx/accept_v2.json"} {
		if !have[p] {
			t.Errorf("%s is missing", p)
		}
	}
}

// Myna's files are those ocr/myna opens, all beside each other.
func TestMynaLock(t *testing.T) {
	files, err := lockedFiles("myna-ocr")
	if err != nil {
		t.Fatal(err)
	}
	size := int64(0)
	for _, a := range files.artifacts {
		if strings.Contains(a.Path, "/") || a.SHA256 == "" || a.Size == 0 {
			t.Errorf("%+v", a)
		}
		size += a.Size
	}
	if len(files.artifacts) != 35 || size>>20 != 58 {
		t.Errorf("%d files, %d MB", len(files.artifacts), size>>20)
	}
}
