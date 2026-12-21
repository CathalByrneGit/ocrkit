package models

import (
	"fmt"
	"path"
	"regexp"
	"sort"
	"strings"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/hub"
)

// Set is one model to choose: a text recogniser together with the detector
// and character list that go with it. Language packs are sets; so is every
// recognition model installed from Hugging Face, paired automatically with
// its repository's dictionary, config and detector (or the default
// detector when the repository has none).
type Set struct {
	ID         string   `json:"id"`   // pass as Spec.Model
	Name       string   `json:"name"` // for display
	Kind       string   `json:"kind"` // "catalogue" (reviewed) or "installed" (from search)
	Family     string   `json:"family,omitempty"`
	Variant    string   `json:"variant,omitempty"`
	Score      string   `json:"score,omitempty"`
	Note       string   `json:"note,omitempty"`
	Reviewed   bool     `json:"reviewed"`
	Repo       string   `json:"repo,omitempty"`
	URL        string   `json:"url,omitempty"`
	Covers     string   `json:"covers,omitempty"`
	Det        string   `json:"det"`
	Rec        string   `json:"rec"`
	Dict       string   `json:"dict,omitempty"`   // character list file, if any
	Config     string   `json:"config,omitempty"` // config.json / YAML card, if any
	DetNote    string   `json:"det_note,omitempty"`
	Size       int64    `json:"size"`
	Ready      bool     `json:"ready"` // downloaded (or embedded)
	Compatible bool     `json:"compatible"`
	Problems   []string `json:"problems,omitempty"`
}

// Sets lists catalogue models (reviewed), then installed recognition
// models (from search, not reviewed).
func (s *Store) Sets() []Set {
	var out []Set
	for _, e := range Catalogue() {
		st := entrySet(e)
		st.URL = hub.RepoURL(st.Repo)
		st.Ready, _ = s.ModelReady(e.ID)
		out = append(out, st)
	}
	for _, in := range s.List() {
		out = append(out, installedSets(in)...)
	}
	return out
}

// FindSet looks a set up by ID (a pack name, or a recogniser's ref).
func (s *Store) FindSet(id string) (Set, bool) {
	for _, st := range s.Sets() {
		if st.ID == id {
			return st, true
		}
	}
	return Set{}, false
}

// supportedNow re-checks a recorded compatibility result against this
// build's operators, so a model rejected by an older runtime shows up once
// its operators are implemented.
func supportedNow(c ModelCheck) (bool, []string) {
	if c.Compatible {
		return true, nil
	}
	ops := map[string]bool{}
	for _, o := range onnx.SupportedOps() {
		ops[o] = true
	}
	var still []string
	for _, u := range c.Unsupported {
		if !ops[u] {
			still = append(still, u)
		}
	}
	return len(still) == 0, still
}

// outputRank reads the rank of a recorded output like "out[a,b,c]".
func outputRank(c ModelCheck) int {
	if len(c.Outputs) == 0 {
		return 0
	}
	o := c.Outputs[0]
	i := strings.LastIndexByte(o, '[')
	if i < 0 || !strings.HasSuffix(o, "]") {
		return 0
	}
	return strings.Count(o[i:], ",") + 1
}

// modelRole is Role by file name, else by output shape: a sequence
// [N,T,C] is a recogniser, a map [N,C,H,W] a detector.
func modelRole(p string, c ModelCheck) string {
	if r := Role(p); r != "" {
		return r
	}
	switch outputRank(c) {
	case 3:
		return "rec"
	case 4:
		return "det"
	}
	return ""
}

func installedSets(in *Installed) []Set {
	checks := map[string]ModelCheck{}
	for _, c := range in.Models {
		checks[c.Path] = c
	}
	var recs, dets, dicts, configs []hub.File
	for _, f := range in.Files {
		switch {
		case isTableFile(in.Repo, f.Path):
			continue // finds tables, reads no text
		case strings.HasSuffix(f.Path, ".onnx"):
			switch modelRole(f.Path, checks[f.Path]) {
			case "rec":
				recs = append(recs, f)
			case "det":
				dets = append(dets, f)
			}
		case strings.HasSuffix(f.Path, ".txt") && !notDict.MatchString(path.Base(f.Path)):
			dicts = append(dicts, f)
		case isConfig(f.Path):
			configs = append(configs, f)
		}
	}
	var out []Set
	for _, r := range recs {
		if catalogueRec(in.Repo, r.Path) {
			continue // offered as a catalogue model
		}
		ref := func(p string) string { return Ref{Repo: in.Repo, Path: p}.String() }
		st := Set{ID: ref(r.Path), Kind: "installed", Repo: in.Repo, URL: hub.RepoURL(in.Repo), Rec: ref(r.Path), Size: r.Size, Ready: true}
		st.Name = in.Repo
		if len(recs) > 1 {
			st.Name += " · " + strings.TrimSuffix(r.Path, ".onnx")
		}
		if d, ok := nearest(r.Path, dicts, dictName.MatchString); ok {
			st.Dict, st.Size = ref(d.Path), st.Size+d.Size
		}
		if c, ok := nearestConfig(r.Path, configs); ok {
			st.Config = ref(c.Path)
		}
		if d, ok := nearest(r.Path, dets, nil); ok {
			st.Det, st.Size = ref(d.Path), st.Size+d.Size
			st.DetNote = "detector from this repository"
		} else {
			st.Det = Ref{Repo: packRepo, Path: packDet}.String()
			st.DetNote = "default detector (PP-OCRv3 DBNet)"
		}
		st.Compatible = true
		for _, p := range []string{r.Path} {
			if ok, still := supportedNow(checks[p]); !ok {
				st.Compatible = false
				st.Problems = append(st.Problems, "unsupported operators: "+strings.Join(still, ", "))
			}
		}
		if st.Dict == "" && st.Config == "" {
			st.Problems = append(st.Problems, "no dictionary or config found: the character list must be in the model's metadata")
		}
		out = append(out, st)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

func isConfig(p string) bool {
	switch path.Ext(p) {
	case ".json", ".yaml", ".yml":
		return !notConfig.MatchString(path.Base(p))
	}
	return false
}

var (
	notDict   = regexp.MustCompile(`(?i)^(readme|requirements|license|notice|changelog|merges)`)
	charFile  = regexp.MustCompile(`(?i)^(vocabs?|dict|charset|characters?|alphabet|keys)[^/]*\.(json|ya?ml)$`)
	notConfig = regexp.MustCompile(`(?i)^(tokenizer|special_tokens|generation_config|added_tokens|vocab\.json|merges)`)
)

// nearest picks the file closest to p: same directory first (sharing the
// most name tokens), then parents. prefer, when set, breaks ties.
func nearest(p string, files []hub.File, prefer func(string) bool) (hub.File, bool) {
	best, bestScore := hub.File{}, -1
	dir := path.Dir(p)
	base := strings.TrimSuffix(path.Base(p), path.Ext(p))
	for _, f := range files {
		score := 0
		fd := path.Dir(f.Path)
		switch {
		case fd == dir:
			score = 100
		case strings.HasPrefix(dir, fd+"/") || fd == ".":
			score = 50 - strings.Count(dir, "/") + strings.Count(fd, "/")
		default:
			score = 10
		}
		fb := strings.TrimSuffix(path.Base(f.Path), path.Ext(f.Path))
		if fb == base {
			score += 20
		}
		for _, t := range strings.FieldsFunc(base, func(r rune) bool { return r == '_' || r == '-' || r == '.' }) {
			if len(t) > 2 && strings.Contains(fb, t) {
				score += 3
			}
		}
		if prefer != nil && prefer(f.Path) {
			score += 5
		}
		if score > bestScore || (score == bestScore && len(f.Path) < len(best.Path)) {
			best, bestScore = f, score
		}
	}
	return best, bestScore >= 0
}

// nearestConfig prefers <model>.yaml / .json beside the model, then a
// character file in its directory (vocabs.json, charset.json), then
// config.json in its directory or the repository root. YAML comes first:
// beside a PaddlePaddle 3 export, inference.json is the program graph and
// inference.yml the config.
func nearestConfig(p string, files []hub.File) (hub.File, bool) {
	stem := strings.TrimSuffix(p, path.Ext(p))
	for _, ext := range []string{".yml", ".yaml", ".json"} {
		for _, f := range files {
			if f.Path == stem+ext {
				return f, true
			}
		}
	}
	for _, f := range files {
		if path.Dir(f.Path) == path.Dir(p) && charFile.MatchString(path.Base(f.Path)) {
			return f, true
		}
	}
	for _, d := range []string{path.Dir(p), "."} {
		for _, f := range files {
			if path.Dir(f.Path) == d && path.Base(f.Path) == "config.json" {
				return f, true
			}
		}
	}
	return hub.File{}, false
}

// Resolved is a spec resolved to files.
type Resolved struct {
	Det, Rec   Ref
	Dict, Conf *Ref // optional
	Set        string
}

// Resolve turns a spec into model files: the chosen set (or language
// pack), with any per-slot overrides applied.
func (s *Store) Resolve(sp Spec) (Resolved, error) {
	var r Resolved
	model := sp.Model
	if model == "" {
		model = sp.Lang
	}
	if model == "" {
		model = "english"
	}
	set, ok := Set{}, false
	if e, inCatalogue := LookupEntry(model); inCatalogue {
		set, ok = entrySet(e), true
	} else if set, ok = s.FindSet(model); !ok {
		// a catalogue reader named by its file (from 'models install' or the
		// old known-models list): it is that catalogue model
		for _, e := range Catalogue() {
			if e.Rec.String() == model {
				set, ok = entrySet(e), true
				break
			}
		}
	}
	if !ok {
		if sp.Rec == "" {
			return r, fmt.Errorf("unknown model %q: use a model from `ocrkit models list`", model)
		}
		set = Set{Det: Ref{Repo: packRepo, Path: packDet}.String()}
	}
	r.Set = set.ID
	parse := func(override, def string) (*Ref, error) {
		v := def
		if override != "" {
			v = override
		}
		if v == "" {
			return nil, nil
		}
		ref, err := ParseRef(v)
		return &ref, err
	}
	det, err := parse(sp.Det, set.Det)
	if err != nil {
		return r, err
	}
	rec, err := parse(sp.Rec, set.Rec)
	if err != nil {
		return r, err
	}
	if r.Dict, err = parse(sp.Dict, set.Dict); err != nil {
		return r, err
	}
	if r.Conf, err = parse("", set.Config); err != nil {
		return r, err
	}
	if sp.Rec != "" && sp.Dict == "" && set.Rec != sp.Rec {
		r.Dict, r.Conf = nil, nil // a different recogniser: don't pair it with this set's characters
	}
	r.Det, r.Rec = *det, *rec
	return r, nil
}
