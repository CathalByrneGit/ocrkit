package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// Reader is a whole OCR reader with models of its own, run in place of
// ocrkit's detector and recogniser: Pleias-OCR (layout/pleias), OCRia-nano
// (ocr/ocria) or Myna (ocr/myna).
type Reader struct {
	ID, Pipeline, About string
	// Lock names a whole-document profile's file list, for a reader that is
	// not a single formula.
	Lock string
}

// MynaID names the Myna whole-page reader.
const MynaID = "myna-document"

// Readers lists the readers -model accepts besides catalogue models.
var Readers = []Reader{
	{ID: "pleias-document", Lock: "pleias-document", About: "whole pages: print, Latin handwriting, maths and tables"},
	{ID: "pleias-extended-document", Lock: "pleias-extended-document", About: "as pleias-document, with CJK, right-to-left and other handwriting"},
	{ID: MynaID, Lock: "myna-ocr", About: "whole scanned pages in many scripts, with layout, tables and maths"},
	{ID: "pleias-printed", Pipeline: "pleias-printed-v1", About: "printed pages in several scripts, with layout and tables"},
	{ID: "pleias-handwriting", Pipeline: "pleias-linenet-v1", About: "pages of Latin handwriting"},
	{ID: "pleias-handwriting-line", Pipeline: "pleias-hw-v1", About: "one 64 px high crop of Latin handwriting"},
	{ID: "pleias-math-line", Pipeline: "pleias-math-v1", About: "one 96 px high crop of a formula, to LaTeX"},
	{ID: OcriaID, Lock: OcriaID, About: "whole pages in many scripts; restricted licence, see ocrkit models pull " + OcriaID},
}

// LookupReader finds a reader by ID.
func LookupReader(id string) (Reader, bool) {
	i := slices.IndexFunc(Readers, func(r Reader) bool { return r.ID == id })
	if i < 0 {
		return Reader{}, false
	}
	return Readers[i], true
}

// ReaderThreshold is the reader's review threshold: its formula's default,
// or the usual 0.8 for a document profile, which sets none.
func ReaderThreshold(id string) float64 {
	if f := snapshot.Formulas[id]; f != nil {
		return f.Presets["default"].Threshold
	}
	return 0.8
}

type readerFiles struct {
	artifacts []Artifact // Repository and Revision filled in
}

// lockedFiles reads a document profile's lock and keeps the files this port
// runs: the models and configs under onnx/ of a Pleias profile, for OCRia its
// detector, router and recognisers, and Myna's files less those only its
// Python code reads.
func lockedFiles(name string) (readerFiles, error) {
	raw, err := builtinCatalogue.ReadFile("catalogue/reference/" + name + ".json")
	if err != nil {
		return readerFiles{}, fmt.Errorf("no file list for %s: %w", name, err)
	}
	var lock struct {
		Repository, Revision string
		Files                map[string]struct {
			SHA256 string
			Size   int64
		}
	}
	if err := json.Unmarshal(raw, &lock); err != nil {
		return readerFiles{}, fmt.Errorf("%s file list: %w", name, err)
	}
	var out readerFiles
	for _, p := range slices.Sorted(maps.Keys(lock.Files)) {
		if !runs(name, p) || path.Clean(p) != p {
			continue
		}
		f := lock.Files[p]
		out.artifacts = append(out.artifacts, Artifact{Repository: lock.Repository, Revision: lock.Revision, Path: p, SHA256: f.SHA256, Size: f.Size})
	}
	if name == OcriaID { // the licence travels with the models
		a := ocriaLicense
		a.Repository, a.Revision = lock.Repository, lock.Revision
		out.artifacts = append(out.artifacts, a)
	}
	return out, nil
}

func runs(lock, p string) bool {
	switch lock {
	case "myna-ocr":
		return !strings.HasSuffix(p, ".marisa") && !strings.HasPrefix(p, "glyphtree") &&
			!slices.Contains([]string{"config.json", "math_cmds.json", "mathdet.json", "meta_W.json", "shrike.json"}, p)
	case OcriaID:
	default:
		return strings.HasPrefix(p, "onnx/")
	}
	// not the copies for CPUs without VNNI, nor the table model
	return !strings.HasSuffix(p, ".u8.onnx") && !strings.HasPrefix(p, "tablenet")
}

func (r Reader) files() (readerFiles, error) {
	if r.Lock != "" {
		return lockedFiles(r.Lock)
	}
	f := snapshot.Formulas[r.ID]
	if f == nil || f.Pipeline != r.Pipeline {
		return readerFiles{}, fmt.Errorf("%s is not in this model list", r.ID)
	}
	var out readerFiles
	for _, a := range f.Artifacts {
		a.Repository, a.Revision = a.repo(f), a.rev(f)
		out.artifacts = append(out.artifacts, a)
	}
	return out, nil
}

// ReaderDir makes the reader's files available, checking each against its
// pinned hash, and returns the directory that holds them.
func (s *Store) ReaderDir(id string) (string, error) {
	r, ok := LookupReader(id)
	if !ok {
		return "", fmt.Errorf("%q is not a reader", id)
	}
	if id == OcriaID && !s.LicenseAccepted(id) {
		return "", errors.New(OcriaTerms)
	}
	files, err := r.files()
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	dir := ""
	for _, a := range files.artifacts {
		p := s.cachePath(a.Repository, a.Path)
		// The readers open files by name from one directory.
		if d := filepath.Dir(p); dir == "" {
			dir = d
		} else if d != dir {
			return "", fmt.Errorf("%s: %s is not beside the other files", id, a.Path)
		}
		if fileSHA256(p) == a.SHA256 {
			continue
		}
		if s.Offline {
			return "", fmt.Errorf("%s is not downloaded (offline mode): run ocrkit models pull %s", id, id)
		}
		s.logf("downloading %s/%s\n", a.Repository, a.Path)
		if err := hub.Download(a.Repository, a.Revision, hub.File{Path: a.Path, Size: a.Size, SHA256: a.SHA256}, p, nil); err != nil {
			return "", err
		}
	}
	return dir, nil
}

// fileSHA256 is the file's hash, or "" if it cannot be read.
func fileSHA256(path string) string {
	f, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}
