package models

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// TablesID pulls Pleias's table structure model (not a catalogue entry: it
// finds tables, it reads no text).
const TablesID = "pleias-tables"

// tableFiles are the table model's files, from the pleias-tables formula.
var tableFiles []Ref

func tableRefs() []Ref { return tableFiles }

// fileReady says whether a pinned file is embedded or cached at its size.
func (s *Store) fileReady(r Ref) (ok, emb bool) {
	if _, e := embedded(r.Repo + "/" + r.Path); e {
		return true, true
	}
	st, err := os.Stat(s.cachePath(r.Repo, r.Path))
	if err != nil {
		return false, false
	}
	if p, pinned := knownFiles[r.Repo+"/"+r.Path]; pinned && st.Size() != p.Size {
		return false, false
	}
	return true, false
}

// modelFiles names a catalogue model (or TablesID) and lists its files.
func modelFiles(id string) (name string, refs []Ref, ok bool) {
	id = canonicalID(id)
	if id == TablesID {
		return "Pleias tables", tableRefs(), true
	}
	e, ok := LookupEntry(id)
	return e.Name(), e.Files(), ok
}

// ModelReady reports whether a catalogue model (or TablesID) is available
// locally: where is "embedded" when every file is compiled in, else "cache".
func (s *Store) ModelReady(id string) (ok bool, where string) {
	_, refs, exists := modelFiles(id)
	if !exists {
		return false, ""
	}
	all := true
	for _, r := range refs {
		ready, emb := s.fileReady(r)
		if !ready {
			return false, ""
		}
		all = all && emb
	}
	if all {
		return true, "embedded"
	}
	return true, "cache"
}

// PullModel downloads a catalogue model (or TablesID).
func (s *Store) PullModel(id string) error {
	if _, ok := LookupPleiasReader(id); ok {
		_, err := s.PleiasDir(id)
		return err
	}
	name, refs, ok := modelFiles(id)
	if !ok {
		return fmt.Errorf("unknown model %q: see ocrkit models list", id)
	}
	if ready, _ := s.ModelReady(id); !ready && s.Offline {
		return fmt.Errorf("%s is not downloaded (offline mode)", name)
	}
	for _, r := range refs {
		if _, err := s.Fetch(r); err != nil {
			return err
		}
	}
	return nil
}

// RemoveModel deletes a downloaded catalogue model's files. A file another
// downloaded model also uses stays, as do embedded files and anything
// else installed from the same repositories.
func (s *Store) RemoveModel(id string) error {
	name, refs, ok := modelFiles(id)
	if !ok {
		return fmt.Errorf("unknown model %q", id)
	}
	id = canonicalID(id)
	inUse := map[string]bool{}
	for _, o := range Catalogue() {
		if o.ID == id {
			continue
		}
		if ready, _ := s.ModelReady(o.ID); ready {
			for _, r := range o.Files() {
				inUse[r.Repo+"/"+r.Path] = true
			}
		}
	}
	drop := map[string]map[string]bool{} // repo -> paths
	anyEmbedded, anyCached := false, false
	for _, r := range refs {
		if _, emb := embedded(r.Repo + "/" + r.Path); emb {
			anyEmbedded = true
			continue
		}
		if _, err := os.Stat(s.cachePath(r.Repo, r.Path)); err != nil {
			continue
		}
		anyCached = true
		if inUse[r.Repo+"/"+r.Path] {
			continue
		}
		if drop[r.Repo] == nil {
			drop[r.Repo] = map[string]bool{}
		}
		drop[r.Repo][r.Path] = true
	}
	if !anyCached {
		if anyEmbedded {
			return fmt.Errorf("%s is built into this binary", name)
		}
		return fmt.Errorf("%s is not downloaded", name)
	}

	// Engines built from these files hold their bytes: drop them first.
	// (Take s.mu before manifestMu, the order Engine → Fetch uses.)
	s.mu.Lock()
	s.engines = nil
	s.mu.Unlock()

	manifestMu.Lock()
	defer manifestMu.Unlock()
	m := s.readManifest()
	for repo, paths := range drop {
		root := filepath.Join(s.dir(), "hub", filepath.FromSlash(repo))
		for rel := range paths {
			cp := s.cachePath(repo, rel)
			if err := os.Remove(cp); err != nil && !os.IsNotExist(err) {
				return err
			}
			for d := filepath.Dir(cp); d != root && strings.HasPrefix(d, root); d = filepath.Dir(d) {
				if os.Remove(d) != nil {
					break
				}
			}
		}
		in := m[repo]
		if in == nil {
			continue
		}
		files := in.Files[:0]
		for _, f := range in.Files {
			if !paths[f.Path] {
				files = append(files, f)
			}
		}
		in.Files = files
		checks := in.Models[:0]
		for _, c := range in.Models {
			if !paths[c.Path] {
				checks = append(checks, c)
			}
		}
		in.Models = checks
		if len(in.Files) == 0 {
			delete(m, repo)
			os.Remove(root)
			if owner := filepath.Dir(root); owner != filepath.Join(s.dir(), "hub") {
				os.Remove(owner) // only if empty
			}
		}
	}
	return s.writeManifest(m)
}

// Others lists installed repositories that hold more than catalogue files:
// models installed from search, not reviewed. In a repository catalogue
// models use, only an ONNX model of its own counts: leftovers of an
// earlier install (configs, graphs) don't make it an other model.
func (s *Store) Others() []*Installed {
	var out []*Installed
	for _, in := range s.List() {
		shared, extra, extraModel := false, false, false
		for _, f := range in.Files {
			if _, pinned := knownFiles[in.Repo+"/"+f.Path]; pinned {
				shared = true
			} else {
				extra = true
				extraModel = extraModel || strings.HasSuffix(f.Path, ".onnx")
			}
		}
		if extraModel || (extra && !shared) {
			out = append(out, in)
		}
	}
	return out
}

// catalogueRec says whether a file is some catalogue model's reader.
func catalogueRec(repo, p string) bool {
	for _, e := range catalogue {
		if e.Rec.Repo == repo && e.Rec.Path == p {
			return true
		}
	}
	return false
}

func entrySet(e Entry) Set {
	ref := func(r *Ref) string {
		if r == nil {
			return ""
		}
		return r.String()
	}
	return Set{ID: e.ID, Name: e.Name(), Kind: "catalogue", Family: e.Family, Variant: e.Variant, Covers: e.Languages,
		Score: e.Score, Note: e.Note, Reviewed: true, Repo: e.Rec.Repo, Det: e.Det.String(), Rec: e.Rec.String(),
		Dict: ref(e.Dict), Config: ref(e.Config), Size: e.Size(), Compatible: true}
}
