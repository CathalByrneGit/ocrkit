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
	for _, r := range PleiasReaders {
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
	if _, err := s.PleiasDir(id); err == nil || !strings.Contains(err.Error(), "ocrkit models pull "+id) {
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
	dir, err := s.PleiasDir(id)
	if err != nil {
		t.Fatal(err)
	}
	f := filepath.Join(dir, "math1d_v2_enc.onnx")
	if b, _ := os.ReadFile(f); string(b) != "weights" || gets != 4 {
		t.Fatalf("%q after %d downloads", b, gets)
	}
	// A damaged cached file is fetched again; good ones are not.
	os.WriteFile(f, []byte("damaged"), 0o644)
	if _, err := s.PleiasDir(id); err != nil || gets != 5 {
		t.Fatalf("%v, %d downloads", err, gets)
	}
	if _, err := s.PleiasDir("pleias-auto"); err == nil {
		t.Fatal("accepted a profile ocrkit does not run")
	}
}
