// Package models resolves, downloads, installs and caches ONNX models.
//
// Models are addressed by references:
//
//	hf:owner/repo/path/in/repo.onnx        latest installed / main revision
//	hf:owner/repo@rev/path/in/repo.onnx    pinned revision
//	/some/local/file.onnx                  local file
package models

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/hub"
	"github.com/CathalByrneGit/ocrkit/layout/pleias"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Ref points at a model file on the Hub or on disk.
type Ref struct {
	Repo, Rev, Path string
	Local           string
}

func (r Ref) String() string {
	if r.Local != "" {
		return r.Local
	}
	rev := ""
	if r.Rev != "" {
		rev = "@" + r.Rev
	}
	return "hf:" + r.Repo + rev + "/" + r.Path
}

// ParseRef parses "hf:owner/repo[@rev]/path" or a local path.
func ParseRef(s string) (Ref, error) {
	if !strings.HasPrefix(s, "hf:") {
		return Ref{Local: s}, nil
	}
	parts := strings.SplitN(strings.TrimPrefix(s, "hf:"), "/", 3)
	if len(parts) < 3 {
		return Ref{}, fmt.Errorf("bad model reference %q (want hf:owner/repo/path)", s)
	}
	name, rev, _ := strings.Cut(parts[1], "@")
	return Ref{Repo: parts[0] + "/" + name, Rev: rev, Path: parts[2]}, nil
}

// Store locates model files: embedded assets, then the cache, then the Hub.
type Store struct {
	Dir     string      // cache directory (default DefaultDir())
	Offline bool        // never download
	Log     io.Writer   // progress messages (nil = silent)
	Options ocr.Options // engine options

	mu      sync.Mutex
	engines map[string]*ocr.Engine
	tables  *pleias.Model
}

// DefaultDir returns the cache location (override with OCRKIT_MODELS).
func DefaultDir() string {
	if d := os.Getenv("OCRKIT_MODELS"); d != "" {
		return d
	}
	if d, err := os.UserCacheDir(); err == nil {
		return filepath.Join(d, "ocrkit")
	}
	return "ocrkit-models"
}

// CacheDir is where the store keeps downloaded models.
func (s *Store) CacheDir() string { return s.dir() }

func (s *Store) dir() string {
	if s.Dir != "" {
		return s.Dir
	}
	return DefaultDir()
}

func (s *Store) logf(format string, a ...any) {
	if s.Log != nil {
		fmt.Fprintf(s.Log, format, a...)
	}
}

func (s *Store) cachePath(repo, p string) string {
	return filepath.Join(s.dir(), "hub", filepath.FromSlash(repo), filepath.FromSlash(p))
}

// Fetch returns a model file's bytes, downloading it if needed.
func (s *Store) Fetch(ref Ref) ([]byte, error) {
	if ref.Local != "" {
		return os.ReadFile(ref.Local)
	}
	if b, ok := embedded(ref.Repo + "/" + ref.Path); ok {
		return b, nil
	}
	known, hasKnown := knownFiles[ref.Repo+"/"+ref.Path]
	cp := s.cachePath(ref.Repo, ref.Path)
	if st, err := os.Stat(cp); err == nil && (!hasKnown || st.Size() == known.Size) {
		return os.ReadFile(cp)
	}
	if s.Offline {
		return nil, fmt.Errorf("%s is not installed (offline mode)", ref)
	}
	rev := ref.Rev
	f := hub.File{Path: ref.Path}
	if hasKnown && rev == "" {
		rev, f = known.Rev, known.File
	} else {
		sha, files, err := hub.RepoInfo(ref.Repo, rev)
		if err != nil {
			return nil, err
		}
		rev = sha
		found := false
		for _, x := range files {
			if x.Path == ref.Path {
				f, found = x, true
			}
		}
		if !found {
			return nil, fmt.Errorf("%s: no such file in %s", ref.Path, ref.Repo)
		}
	}
	s.logf("downloading %s/%s (%.1f MB)\n", ref.Repo, ref.Path, float64(f.Size)/1e6)
	if err := hub.Download(ref.Repo, rev, f, cp, nil); err != nil {
		return nil, err
	}
	s.recordFile(ref.Repo, rev, f)
	return os.ReadFile(cp)
}

// ---- installed repositories ----

// ModelCheck records goonnx compatibility of an installed .onnx file.
type ModelCheck struct {
	Path        string   `json:"path"`
	Compatible  bool     `json:"compatible"`
	Unsupported []string `json:"unsupported,omitempty"`
	Inputs      []string `json:"inputs,omitempty"`
	Outputs     []string `json:"outputs,omitempty"`
}

// Installed is a locally installed Hub repository.
type Installed struct {
	Repo      string       `json:"repo"`
	Revision  string       `json:"revision"`
	Files     []hub.File   `json:"files"`
	Models    []ModelCheck `json:"models"`
	UpdatedAt time.Time    `json:"updated_at"`
}

func (s *Store) manifestPath() string { return filepath.Join(s.dir(), "installed.json") }

func (s *Store) readManifest() map[string]*Installed {
	m := map[string]*Installed{}
	if b, err := os.ReadFile(s.manifestPath()); err == nil {
		json.Unmarshal(b, &m)
	}
	return m
}

func (s *Store) writeManifest(m map[string]*Installed) error {
	os.MkdirAll(s.dir(), 0o755)
	b, _ := json.MarshalIndent(m, "", "  ")
	return os.WriteFile(s.manifestPath(), b, 0o644)
}

var manifestMu sync.Mutex

func (s *Store) recordFile(repo, rev string, f hub.File) {
	manifestMu.Lock()
	defer manifestMu.Unlock()
	m := s.readManifest()
	in := m[repo]
	if in == nil {
		in = &Installed{Repo: repo}
		m[repo] = in
	}
	in.Revision = rev
	in.UpdatedAt = time.Now()
	replaced := false
	for i := range in.Files {
		if in.Files[i].Path == f.Path {
			in.Files[i], replaced = f, true
		}
	}
	if !replaced {
		in.Files = append(in.Files, f)
	}
	if strings.HasSuffix(f.Path, ".onnx") {
		chk := checkModel(s.cachePath(repo, f.Path), f.Path)
		kept := in.Models[:0]
		for _, c := range in.Models {
			if c.Path != f.Path {
				kept = append(kept, c)
			}
		}
		in.Models = append(kept, chk)
	}
	s.writeManifest(m)
}

func checkModel(file, rel string) ModelCheck {
	c := ModelCheck{Path: rel}
	mi, err := onnx.InspectFile(file)
	if err != nil {
		c.Unsupported = []string{"parse error: " + err.Error()}
		return c
	}
	c.Compatible = mi.Supported()
	c.Unsupported = mi.Unsupported
	for _, in := range mi.Inputs {
		c.Inputs = append(c.Inputs, in.Name+in.ShapeString())
	}
	for _, o := range mi.Outputs {
		c.Outputs = append(c.Outputs, o.Name+o.ShapeString())
	}
	return c
}

// DefaultPatterns selects files installed when none are specified.
var DefaultPatterns = []string{"*.onnx", "*.txt", "*.json", "*.yml", "*.yaml"}

// RemoteFiles lists a Hub repository's files matching patterns.
func RemoteFiles(repo, rev string, patterns []string) (string, []hub.File, error) {
	sha, files, err := hub.RepoInfo(repo, rev)
	if err != nil {
		return "", nil, err
	}
	if len(patterns) == 0 {
		return sha, files, nil
	}
	var out []hub.File
	for _, f := range files {
		for _, p := range patterns {
			if ok, _ := path.Match(p, f.Path); ok || matchBase(p, f.Path) {
				out = append(out, f)
				break
			}
		}
	}
	return sha, out, nil
}

func matchBase(pattern, p string) bool {
	if strings.Contains(pattern, "/") {
		return false
	}
	ok, _ := path.Match(pattern, path.Base(p))
	return ok
}

// Install downloads files from a Hub repo (default: ONNX models plus
// dictionaries/configs) and checks each model's compatibility with goonnx.
func (s *Store) Install(repo, rev string, patterns []string, progress func(file string, done, total int64)) (*Installed, error) {
	if len(patterns) == 0 {
		patterns = DefaultPatterns
	}
	sha, files, err := RemoteFiles(repo, rev, patterns)
	if err != nil {
		return nil, err
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("no files in %s match %v", repo, patterns)
	}
	for _, f := range files {
		cp := s.cachePath(repo, f.Path)
		if st, err := os.Stat(cp); err == nil && st.Size() == f.Size {
			s.recordFile(repo, sha, f)
			continue
		}
		var pf hub.Progress
		if progress != nil {
			name := f.Path
			pf = func(d, t int64) { progress(name, d, t) }
		} else {
			s.logf("downloading %s (%.1f MB)\n", f.Path, float64(f.Size)/1e6)
		}
		if err := hub.Download(repo, sha, f, cp, pf); err != nil {
			return nil, err
		}
		s.recordFile(repo, sha, f)
	}
	return s.readManifest()[repo], nil
}

// List returns installed repositories sorted by name.
func (s *Store) List() []*Installed {
	m := s.readManifest()
	var out []*Installed
	for _, v := range m {
		out = append(out, v)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Repo < out[j].Repo })
	return out
}

// Remove deletes an installed repository's files.
func (s *Store) Remove(repo string) error {
	manifestMu.Lock()
	defer manifestMu.Unlock()
	m := s.readManifest()
	if _, ok := m[repo]; !ok {
		return fmt.Errorf("%s is not installed", repo)
	}
	delete(m, repo)
	if err := os.RemoveAll(filepath.Join(s.dir(), "hub", filepath.FromSlash(repo))); err != nil {
		return err
	}
	return s.writeManifest(m)
}

// RemovePack deletes a downloaded language pack's files. The detector is
// shared by every pack, so it goes only with the last pack that uses it.
// Files compiled into the binary stay; other files installed from the
// pack repository are untouched.
func (s *Store) RemovePack(name string) error {
	p, ok := packs[name]
	if !ok {
		return fmt.Errorf("unknown language pack %q", name)
	}
	cached := func(r Ref) bool {
		_, err := os.Stat(s.cachePath(r.Repo, r.Path))
		return err == nil
	}
	drop := map[string]bool{}
	for _, r := range []Ref{p.rec(), p.dict()} {
		if cached(r) {
			drop[r.Path] = true
		}
	}
	if len(drop) == 0 {
		if _, emb := embedded(p.rec().Repo + "/" + p.rec().Path); emb {
			return fmt.Errorf("%s is built into this binary", name)
		}
		return fmt.Errorf("%s is not downloaded", name)
	}
	shared := false
	for _, o := range packs {
		if o.Name != name && cached(o.rec()) {
			shared = true
		}
	}
	if !shared && cached(p.det()) {
		drop[p.det().Path] = true
	}

	// Engines built from these files hold their bytes: drop them first.
	// (Take s.mu before manifestMu, the order Engine → Fetch uses.)
	s.mu.Lock()
	s.engines = nil
	s.mu.Unlock()

	manifestMu.Lock()
	defer manifestMu.Unlock()
	for rel := range drop {
		cp := s.cachePath(packRepo, rel)
		if err := os.Remove(cp); err != nil && !os.IsNotExist(err) {
			return err
		}
		// tidy now-empty directories up to the repo root
		root := filepath.Join(s.dir(), "hub", filepath.FromSlash(packRepo))
		for d := filepath.Dir(cp); d != root && strings.HasPrefix(d, root); d = filepath.Dir(d) {
			if os.Remove(d) != nil {
				break
			}
		}
	}
	m := s.readManifest()
	if in := m[packRepo]; in != nil {
		files := in.Files[:0]
		for _, f := range in.Files {
			if !drop[f.Path] {
				files = append(files, f)
			}
		}
		in.Files = files
		checks := in.Models[:0]
		for _, c := range in.Models {
			if !drop[c.Path] {
				checks = append(checks, c)
			}
		}
		in.Models = checks
		if len(in.Files) == 0 {
			delete(m, packRepo)
			os.Remove(filepath.Join(s.dir(), "hub", filepath.FromSlash(packRepo)))
		}
	}
	return s.writeManifest(m)
}

// ---- engines ----

// Spec selects OCR models: one model (a language pack or an installed set,
// see Sets), optionally with per-slot overrides.
type Spec struct {
	Model          string // a pack name or a set ID (default: Lang, else "english")
	Lang           string // built-in pack name, kept for older callers
	Det, Rec, Dict string // optional overrides (refs)
}

func (sp Spec) key() string {
	return sp.Model + "|" + sp.Lang + "|" + sp.Det + "|" + sp.Rec + "|" + sp.Dict
}

// Describe names the models a spec resolves to, for display.
func (s *Store) Describe(sp Spec) (det, rec, dict string) {
	r, err := s.Resolve(sp)
	if err != nil {
		return "", "", ""
	}
	if r.Dict != nil {
		dict = r.Dict.String()
	} else if r.Conf != nil {
		dict = r.Conf.String()
	}
	return r.Det.String(), r.Rec.String(), dict
}

// Engine returns a cached engine for the spec, fetching models as needed.
func (s *Store) Engine(sp Spec) (*ocr.Engine, error) {
	r, err := s.Resolve(sp)
	if err != nil {
		return nil, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if e, ok := s.engines[sp.key()]; ok {
		return e, nil
	}
	var ms ocr.ModelSet
	if ms.Det, err = s.Fetch(r.Det); err != nil {
		return nil, err
	}
	if ms.Rec, err = s.Fetch(r.Rec); err != nil {
		return nil, err
	}
	ms.RecName = path.Base(r.Rec.Path)
	if r.Dict != nil {
		if ms.Dict, err = s.Fetch(*r.Dict); err != nil {
			return nil, err
		}
	}
	if r.Conf != nil {
		if ms.Config, err = s.Fetch(*r.Conf); err != nil {
			return nil, err
		}
	}
	e, err := ocr.New(ms, s.Options)
	if err != nil {
		return nil, err
	}
	if s.engines == nil {
		s.engines = map[string]*ocr.Engine{}
	}
	s.engines[sp.key()] = e
	return e, nil
}

// PackStatus reports whether a built-in pack is available locally.
func (s *Store) PackStatus(lang string) (ok bool, where string) {
	p, exists := packs[lang]
	if !exists {
		return false, ""
	}
	where = "cache"
	allEmbedded := true
	for _, r := range []Ref{p.det(), p.rec(), p.dict()} {
		if _, emb := embedded(r.Repo + "/" + r.Path); emb {
			continue
		}
		allEmbedded = false
		st, err := os.Stat(s.cachePath(r.Repo, r.Path))
		if err != nil || st.Size() != knownFiles[r.Repo+"/"+r.Path].Size {
			return false, ""
		}
	}
	if allEmbedded {
		where = "embedded"
	}
	return true, where
}

// MatchesDefault reports whether Install would fetch p by default.
func MatchesDefault(p string) bool {
	for _, pat := range DefaultPatterns {
		if matchBase(pat, p) {
			return true
		}
	}
	return false
}
