package models

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// OCRia is not downloaded or run until its licence has been accepted.
func TestOcriaNeedsAcceptance(t *testing.T) {
	gets := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gets++
		http.NotFound(w, r)
	}))
	defer srv.Close()
	t.Setenv("HF_ENDPOINT", srv.URL)
	s := &Store{Dir: t.TempDir()}
	for _, err := range []error{s.PullModel(OcriaID), func() error { _, err := s.ReaderDir(OcriaID); return err }()} {
		if err == nil || !strings.Contains(err.Error(), "-accept-license") || !strings.Contains(err.Error(), "$2,000,000") {
			t.Fatalf("want the licence terms, got %v", err)
		}
	}
	if gets != 0 {
		t.Fatalf("%d requests before acceptance", gets)
	}
	if err := s.AcceptLicense(OcriaID); err != nil {
		t.Fatal(err)
	}
	// accepted: the store now tries to download
	if _, err := s.ReaderDir(OcriaID); err == nil || strings.Contains(err.Error(), "-accept-license") || gets == 0 {
		t.Fatalf("after acceptance: %v, %d requests", err, gets)
	}
	// the acceptance is remembered
	if !(&Store{Dir: s.Dir}).LicenseAccepted(OcriaID) {
		t.Fatal("acceptance forgotten")
	}
	if s.AcceptLicense("pleias-document") == nil {
		t.Fatal("accepted a licence that does not need it")
	}
}

// Only what the reader runs is downloaded, with the licence it came with.
func TestOcriaFiles(t *testing.T) {
	r, ok := LookupReader(OcriaID)
	if !ok {
		t.Fatal("not listed")
	}
	f, err := r.files()
	if err != nil {
		t.Fatal(err)
	}
	have := map[string]bool{}
	for _, a := range f.artifacts {
		have[a.Path] = a.SHA256 != "" && a.Size > 0
	}
	if len(have) != 16 {
		t.Errorf("%d files: %v", len(have), have)
	}
	for _, p := range []string{"LICENSE", "det.onnx", "det.meta.json", "router.onnx", "rec_latin.onnx", "rec_world.charset.json", "rec_rtl.meta.json"} {
		if !have[p] {
			t.Errorf("%s is missing", p)
		}
	}
}
