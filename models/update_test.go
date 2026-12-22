package models

import (
	"archive/tar"
	"bytes"
	"compress/gzip"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const fakeSHA = "0123456789abcdef0123456789abcdef01234567"

// fakeGitHub serves FormulasRepo from files (repository paths to bodies).
func fakeGitHub(t *testing.T, files map[string][]byte) {
	t.Helper()
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	tw := tar.NewWriter(zw)
	top := "CathalByrneGit-ocr-formulas-0123456/"
	tw.WriteHeader(&tar.Header{Name: top, Typeflag: tar.TypeDir, Mode: 0o755})
	for name, b := range files {
		tw.WriteHeader(&tar.Header{Name: top + name, Typeflag: tar.TypeReg, Mode: 0o644, Size: int64(len(b))})
		tw.Write(b)
	}
	tw.Close()
	zw.Close()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/repos/" + FormulasRepo + "/commits/main":
			if r.Header.Get("Accept") != "application/vnd.github.sha" {
				http.Error(w, "want the sha media type", 400)
				return
			}
			w.Write([]byte(fakeSHA))
		case "/repos/" + FormulasRepo + "/tarball/" + fakeSHA:
			w.Write(buf.Bytes())
		default:
			http.NotFound(w, r)
		}
	}))
	old := githubAPI
	githubAPI = srv.URL
	t.Cleanup(func() { githubAPI = old; srv.Close() })
}

// builtinFiles is the built-in catalogue as repository files, plus a README.
func builtinFiles(t *testing.T) map[string][]byte {
	files := map[string][]byte{"README.md": []byte("not read")}
	err := fs.WalkDir(builtinCatalogue, "catalogue", func(p string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || strings.HasSuffix(p, "SOURCE") {
			return err
		}
		b, err := fs.ReadFile(builtinCatalogue, p)
		files[strings.TrimPrefix(p, "catalogue/")] = b
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return files
}

// keepCatalogue restores the catalogue in use when the test ends.
func keepCatalogue(t *testing.T) {
	old := snapshot
	t.Cleanup(func() {
		if err := UseSnapshot(old); err != nil {
			t.Fatal(err)
		}
	})
}

func TestUpdateCatalogue(t *testing.T) {
	keepCatalogue(t)
	files := builtinFiles(t)
	// a newer version of a model ocrkit has not verified: no longer offered
	f := files["formulas/ppocr-v3-greek.json"]
	files["formulas/ppocr-v3-greek.json"] = bytes.Replace(f, []byte(`"version": "0.1.0"`), []byte(`"version": "0.2.0"`), 1)
	fakeGitHub(t, files)
	s := &Store{Dir: t.TempDir()}
	sha, err := s.UpdateCatalogue("")
	if err != nil {
		t.Fatal(err)
	}
	if sha != fakeSHA {
		t.Fatalf("sha %s", sha)
	}
	if _, ok := LookupEntry("ppocr-v3-greek"); ok {
		t.Fatal("a formula at an unverified version is offered")
	}
	if !strings.Contains(CatalogueSource(), "ocr-formulas 0123456789ab") {
		t.Fatalf("source %q", CatalogueSource())
	}
	if _, err := os.Stat(filepath.Join(s.CacheDir(), "catalogue", "README.md")); err == nil {
		t.Fatal("saved a file outside the catalogue")
	}

	// a fresh start reads the saved copy
	if err := UseSnapshot(builtinSnapshot(t)); err != nil {
		t.Fatal(err)
	}
	if err := (&Store{Dir: s.Dir}).LoadCatalogue(); err != nil {
		t.Fatal(err)
	}
	if _, ok := LookupEntry("ppocr-v3-greek"); ok || !strings.HasPrefix(CatalogueSource(), "ocr-formulas") {
		t.Fatalf("saved catalogue not loaded: %s", CatalogueSource())
	}
}

func TestUpdateCatalogueRejectsBadFormula(t *testing.T) {
	keepCatalogue(t)
	files := builtinFiles(t)
	files["formulas/ppocr-v3-greek.json"] = bytes.Replace(files["formulas/ppocr-v3-greek.json"], []byte(`"license"`), []byte(`"licence"`), 1)
	fakeGitHub(t, files)
	s := &Store{Dir: t.TempDir()}
	before := CatalogueSource()
	if _, err := s.UpdateCatalogue(""); err == nil {
		t.Fatal("accepted a formula with an unknown field")
	}
	if CatalogueSource() != before {
		t.Fatal("catalogue changed after a failed update")
	}
	if _, err := os.Stat(filepath.Join(s.CacheDir(), "catalogue")); err == nil {
		t.Fatal("saved a catalogue that failed its checks")
	}
	if err := s.LoadCatalogue(); err != nil {
		t.Fatalf("no saved catalogue should be a no-op: %v", err)
	}
}

func TestUpdateCatalogueOffline(t *testing.T) {
	if _, err := (&Store{Dir: t.TempDir(), Offline: true}).UpdateCatalogue(""); err == nil {
		t.Fatal("updated while offline")
	}
}

func TestLoadCatalogueReportsBrokenCopy(t *testing.T) {
	keepCatalogue(t)
	s := &Store{Dir: t.TempDir()}
	dir := filepath.Join(s.Dir, "catalogue")
	os.MkdirAll(filepath.Join(dir, "formulas"), 0o755)
	os.WriteFile(filepath.Join(dir, "SOURCE"), []byte(fakeSHA+"\n2026-12-21\n"), 0o644)
	before := CatalogueSource()
	if err := s.LoadCatalogue(); err == nil {
		t.Fatal("a saved catalogue with no formulas was accepted")
	}
	if CatalogueSource() != before {
		t.Fatal("catalogue changed")
	}
}

func builtinSnapshot(t *testing.T) *Snapshot {
	sub, _ := fs.Sub(builtinCatalogue, "catalogue")
	s, err := ReadSnapshot(sub, "built in")
	if err != nil {
		t.Fatal(err)
	}
	return s
}

// A file pinned at two revisions with one hash downloads from the revision
// of the first formula by ID, every time.
func TestUseSnapshotSharedFileRevision(t *testing.T) {
	keepCatalogue(t)
	files := builtinFiles(t)
	const rev = "1111111111111111111111111111111111111111"
	g := files["formulas/ppocr-v3-greek.json"]
	g = bytes.Replace(g, []byte(`"ppocr-v3-greek"`), []byte(`"aaa-greek"`), 1)
	// the formula's own revision (the network's), not the detector's
	g = bytes.Replace(g, []byte(`"revision": "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"`), []byte(`"revision": "`+rev+`"`), 1)
	files["formulas/aaa-greek.json"] = g
	dir := t.TempDir()
	for name, b := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		os.MkdirAll(filepath.Dir(p), 0o755)
		os.WriteFile(p, b, 0o644)
	}
	for range 20 {
		s, err := ReadSnapshot(os.DirFS(dir), "test")
		if err != nil {
			t.Fatal(err)
		}
		if err := UseSnapshot(s); err != nil {
			t.Fatal(err)
		}
		f := s.Formulas["aaa-greek"]
		r := f.Ref("network")
		if got := knownFiles[r.Repo+"/"+r.Path].Rev; got != rev {
			t.Fatalf("revision %s, want %s", got, rev)
		}
	}
}
