package models

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// PleiasReader is a whole Pleias-OCR reader, run by layout/pleias in place
// of ocrkit's detector and recogniser.
type PleiasReader struct {
	ID, Pipeline, About string
}

// PleiasReaders lists the readers -model accepts besides catalogue models.
var PleiasReaders = []PleiasReader{
	{"pleias-printed", "pleias-printed-v1", "printed pages in several scripts, with layout and tables"},
	{"pleias-handwriting", "pleias-linenet-v1", "pages of Latin handwriting"},
	{"pleias-handwriting-line", "pleias-hw-v1", "one 64 px high crop of Latin handwriting"},
	{"pleias-math-line", "pleias-math-v1", "one 96 px high crop of a formula, to LaTeX"},
}

// LookupPleiasReader finds a reader by ID.
func LookupPleiasReader(id string) (PleiasReader, bool) {
	i := slices.IndexFunc(PleiasReaders, func(r PleiasReader) bool { return r.ID == id })
	if i < 0 {
		return PleiasReader{}, false
	}
	return PleiasReaders[i], true
}

// PleiasThreshold is the reader formula's default review threshold.
func PleiasThreshold(id string) float64 {
	if f := snapshot.Formulas[id]; f != nil {
		return f.Presets["default"].Threshold
	}
	return 0
}

// PleiasDir makes the reader's files available, checking each against the
// formula's hash, and returns the directory that holds them.
func (s *Store) PleiasDir(id string) (string, error) {
	r, ok := LookupPleiasReader(id)
	f := snapshot.Formulas[id]
	if !ok || f == nil || f.Pipeline != r.Pipeline {
		return "", fmt.Errorf("%q is not a Pleias reader in this model list", id)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	dir := ""
	for role, a := range f.Artifacts {
		repo := a.repo(f)
		p := s.cachePath(repo, a.Path)
		// The readers open files by name from one directory.
		if d := filepath.Dir(p); dir == "" {
			dir = d
		} else if d != dir {
			return "", fmt.Errorf("%s: %s is not beside the other files", id, role)
		}
		if fileSHA256(p) == a.SHA256 {
			continue
		}
		if s.Offline {
			return "", fmt.Errorf("%s is not downloaded (offline mode): run ocrkit models pull %s", id, id)
		}
		s.logf("downloading %s/%s\n", repo, a.Path)
		if err := hub.Download(repo, a.rev(f), hub.File{Path: a.Path, Size: a.Size, SHA256: a.SHA256}, p, nil); err != nil {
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
