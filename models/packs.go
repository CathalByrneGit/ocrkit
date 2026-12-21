package models

import (
	"sort"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// PaddleOCR v3 language packs, from the ppocr-v3-<lang> formulas. Their
// detector is also the default for a reader given by file alone.
var (
	packRepo     string
	packRevision string
	packDet      string
)

// Pack is a built-in OCR language pack.
type Pack struct {
	Name    string
	Covers  string
	detRef  Ref
	recRef  Ref
	dictRef Ref
}

func (p Pack) det() Ref  { return p.detRef }
func (p Pack) rec() Ref  { return p.recRef }
func (p Pack) dict() Ref { return p.dictRef }

// SizeMB is the recognition model download size.
func (p Pack) SizeMB() float64 { return float64(knownFiles[p.rec().Repo+"/"+p.rec().Path].Size) / 1e6 }

// Files lists the pack's file references.
func (p Pack) Files() []Ref { return []Ref{p.det(), p.rec(), p.dict()} }

var packs = map[string]Pack{}

// pinned is a file fixed at one revision, with its size and SHA-256.
type pinned struct {
	Rev string
	hub.File
}

// pinned files (packs, catalogue entries, table model), keyed by repo/path
var knownFiles = map[string]pinned{}

func fileOf(a Artifact) hub.File { return hub.File{Path: a.Path, Size: a.Size, SHA256: a.SHA256} }

// Packs lists built-in language packs.
func Packs() []Pack {
	var out []Pack
	for _, p := range packs {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// LookupPack returns a pack by name.
func LookupPack(name string) (Pack, bool) { p, ok := packs[name]; return p, ok }
