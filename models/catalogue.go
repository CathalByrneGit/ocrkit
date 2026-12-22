package models

import (
	"embed"
	"fmt"
	"io/fs"
	"slices"
	"sort"
	"strings"
)

// Entry is a model ocrkit offers: an ocr-formulas formula whose pipeline
// ocrkit runs, and which ocrkit's review (verification/ocrkit.json) covers
// at the formula's current version. To the user it is one choice,
// "Family · Variant"; its parts stay out of sight.
type Entry struct {
	ID         string // what -model takes: the formula ID
	Family     string // "PaddleOCR v6"
	Variant    string // "Small"
	Languages  string
	Note       string
	Score      string // strings read right on the review pages, "N/M"
	Reviewed   string // when, "2026-12"
	Version    string // the formula version reviewed
	Pipeline   string // "paddle-page-v1"
	Det, Rec   Ref
	Dict       *Ref               // character list, or
	Config     *Ref               // a config carrying it
	Thresholds map[string]float64 // review threshold per preset
}

// Name is how the entry is shown: "PaddleOCR v6 · Small".
func (e Entry) Name() string {
	if e.Variant == "" {
		return e.Family
	}
	return e.Family + " · " + e.Variant
}

// Files lists the entry's pinned files.
func (e Entry) Files() []Ref {
	out := []Ref{e.Det, e.Rec}
	for _, r := range []*Ref{e.Dict, e.Config} {
		if r != nil {
			out = append(out, *r)
		}
	}
	return out
}

// Size is the entry's total download size.
func (e Entry) Size() int64 {
	var n int64
	for _, r := range e.Files() {
		n += knownFiles[r.Repo+"/"+r.Path].Size
	}
	return n
}

// DefaultModel is the model used when none is named.
const DefaultModel = "ppocr-v3-english"

// v3Prefix: PaddleOCR v3 language packs keep their old IDs ("english",
// "latin", ...) as aliases, and serve -lang.
const v3Prefix = "ppocr-v3-"

// displayOrder is ocrkit's presentation order. Models it doesn't name
// follow, by ID.
var displayOrder = []string{
	"ppocr-v3-english", "ppocr-v3-arabic", "ppocr-v3-chinese", "ppocr-v3-eslav", "ppocr-v3-greek", "ppocr-v3-hindi",
	"ppocr-v3-korean", "ppocr-v3-latin", "ppocr-v3-tamil", "ppocr-v3-telugu", "ppocr-v3-thai",
	"ppocr-v6-tiny", "ppocr-v6-small", "ppocr-v6-medium",
	"ppocr-v5-mobile", "ppocr-v5-server", "ppocr-v5-english", "ppocr-v5-latin",
}

//go:embed catalogue
var builtinCatalogue embed.FS

var (
	catalogue []Entry
	snapshot  *Snapshot
)

// Catalogue lists the models ocrkit offers, in display order.
func Catalogue() []Entry { return catalogue }

// CatalogueSource says which catalogue is in use: "built in (<commit>)" or
// the commit fetched by `ocrkit models update`.
func CatalogueSource() string { return snapshot.Source }

// LookupEntry finds an offered model by ID or old alias ("english").
func LookupEntry(id string) (Entry, bool) {
	for _, e := range catalogue {
		if e.ID == id || e.ID == v3Prefix+id {
			return e, true
		}
	}
	return Entry{}, false
}

// canonicalID maps an alias ("english") to its formula ID; other IDs pass
// through.
func canonicalID(id string) string {
	if e, ok := LookupEntry(id); ok {
		return e.ID
	}
	return id
}

// Runs says whether ocrkit implements a pipeline for the model list.
func Runs(pipeline string) bool { return pipeline == "paddle-page-v1" }

func init() {
	sub, err := fs.Sub(builtinCatalogue, "catalogue")
	if err != nil {
		panic(err)
	}
	src, _ := fs.ReadFile(sub, "SOURCE")
	s, err := ReadSnapshot(sub, "built in, ocr-formulas "+short(strings.Fields(string(src) + " unknown")[0]))
	if err == nil {
		err = UseSnapshot(s)
	}
	if err != nil {
		panic("models: built-in catalogue: " + err.Error())
	}
}

// UseSnapshot makes s the catalogue: the model list, the language packs
// and every file pin come from it. It must hold the default model and the
// table model.
func UseSnapshot(s *Snapshot) error {
	files := map[string]pinned{}
	var entries []Entry
	newPacks := map[string]Pack{}
	pinArt := func(f *Formula, role string, need bool) (Ref, error) {
		a := f.Artifacts[role]
		r := f.Ref(role)
		if a.Size == 0 {
			if need {
				return r, fmt.Errorf("%s: %s has no size", f.ID, role)
			}
			return r, nil
		}
		// A file pinned at several revisions (same bytes) downloads from
		// the first formula's, by ID, so the choice does not vary.
		if _, ok := files[r.Repo+"/"+r.Path]; !ok {
			files[r.Repo+"/"+r.Path] = pinned{a.rev(f), fileOf(a)}
		}
		return r, nil
	}
	ids := make([]string, 0, len(s.Formulas))
	for id := range s.Formulas {
		ids = append(ids, id)
	}
	slices.Sort(ids)
	for _, id := range ids {
		f := s.Formulas[id]
		for role := range f.Artifacts {
			if _, err := pinArt(f, role, false); err != nil {
				return err
			}
		}
	}
	rank := func(id string) int {
		for i, x := range displayOrder {
			if x == id {
				return i
			}
		}
		return len(displayOrder)
	}
	sort.Slice(ids, func(i, j int) bool {
		ri, rj := rank(ids[i]), rank(ids[j])
		if ri != rj {
			return ri < rj
		}
		return ids[i] < ids[j]
	})
	for _, id := range ids {
		f := s.Formulas[id]
		v, reviewed := s.Verified[id]
		if !Runs(f.Pipeline) || !reviewed || v.Version != f.Version || f.Display == nil {
			continue
		}
		e := Entry{ID: f.ID, Family: f.Display.Family, Variant: f.Display.Variant, Languages: f.Display.Languages,
			Note: f.Display.Note, Score: v.Score, Reviewed: v.Date, Version: f.Version, Pipeline: f.Pipeline,
			Thresholds: map[string]float64{}}
		if e.Score == "" {
			e.Score = "not scored"
			if v.Note != "" {
				e.Score += ": " + strings.ToLower(v.Note[:1]) + strings.TrimSuffix(v.Note[1:], ".")
			}
		}
		for name, p := range f.Presets {
			e.Thresholds[name] = p.Threshold
		}
		var err error
		for role, dst := range map[string]*Ref{"detector": &e.Det, "network": &e.Rec} {
			if *dst, err = pinArt(f, role, true); err != nil {
				return err
			}
		}
		cfg, err := pinArt(f, "config", true)
		if err != nil {
			return err
		}
		if strings.HasSuffix(cfg.Path, ".txt") {
			e.Dict = &cfg
		} else {
			e.Config = &cfg
		}
		entries = append(entries, e)
		if name, ok := strings.CutPrefix(f.ID, v3Prefix); ok && e.Dict != nil {
			newPacks[name] = Pack{Name: name, Covers: e.Languages, detRef: e.Det, recRef: e.Rec, dictRef: *e.Dict}
		}
	}
	def, ok := newPacks[strings.TrimPrefix(DefaultModel, v3Prefix)]
	if !ok {
		return fmt.Errorf("catalogue lacks the default model %s", DefaultModel)
	}
	t, ok := s.Formulas[TablesID]
	if !ok || t.Repository != PleiasRepo {
		return fmt.Errorf("catalogue lacks the table model %s", TablesID)
	}
	var tables []Ref
	for _, role := range []string{"network", "glyphs"} {
		r, err := pinArt(t, role, true)
		if err != nil {
			return err
		}
		tables = append(tables, r)
	}
	knownFiles, catalogue, packs, snapshot, tableFiles = files, entries, newPacks, s, tables
	packRepo, packDet = def.detRef.Repo, def.detRef.Path
	packRevision = files[packRepo+"/"+packDet].Rev
	return nil
}
