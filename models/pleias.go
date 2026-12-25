package models

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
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

// PleiasReader is a whole Pleias-OCR reader, run by layout/pleias in place
// of ocrkit's detector and recogniser.
type PleiasReader struct {
	ID, Pipeline, About string
	// Lock names a whole-document profile's file list, for a reader that is
	// not a single formula.
	Lock string
}

// PleiasReaders lists the readers -model accepts besides catalogue models.
var PleiasReaders = []PleiasReader{
	{ID: "pleias-document", Lock: "pleias-document", About: "whole pages: print, Latin handwriting, maths and tables"},
	{ID: "pleias-extended-document", Lock: "pleias-extended-document", About: "as pleias-document, with CJK, right-to-left and other handwriting"},
	{ID: "pleias-printed", Pipeline: "pleias-printed-v1", About: "printed pages in several scripts, with layout and tables"},
	{ID: "pleias-handwriting", Pipeline: "pleias-linenet-v1", About: "pages of Latin handwriting"},
	{ID: "pleias-handwriting-line", Pipeline: "pleias-hw-v1", About: "one 64 px high crop of Latin handwriting"},
	{ID: "pleias-math-line", Pipeline: "pleias-math-v1", About: "one 96 px high crop of a formula, to LaTeX"},
}

// LookupPleiasReader finds a reader by ID.
func LookupPleiasReader(id string) (PleiasReader, bool) {
	i := slices.IndexFunc(PleiasReaders, func(r PleiasReader) bool { return r.ID == id })
	if i < 0 {
		return PleiasReader{}, false
	}
	return PleiasReaders[i], true
}

// PleiasThreshold is the reader's review threshold: its formula's default,
// or Pleias's usual 0.8 for a document profile, which sets none.
func PleiasThreshold(id string) float64 {
	if f := snapshot.Formulas[id]; f != nil {
		return f.Presets["default"].Threshold
	}
	return 0.8
}

type readerFiles struct {
	artifacts []Artifact // Repository and Revision filled in
}

// lockedFiles reads a document profile's lock: the files under onnx/, which
// are all this port runs.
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
		if !strings.HasPrefix(p, "onnx/") || path.Clean(p) != p {
			continue
		}
		f := lock.Files[p]
		out.artifacts = append(out.artifacts, Artifact{Repository: lock.Repository, Revision: lock.Revision, Path: p, SHA256: f.SHA256, Size: f.Size})
	}
	return out, nil
}

func (r PleiasReader) files() (readerFiles, error) {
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

// PleiasDir makes the reader's files available, checking each against its
// pinned hash, and returns the directory that holds them.
func (s *Store) PleiasDir(id string) (string, error) {
	r, ok := LookupPleiasReader(id)
	if !ok {
		return "", fmt.Errorf("%q is not a Pleias reader", id)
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
