package models

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"math"
	"path"
	"regexp"
	"sort"
	"strings"
)

// Formulas are ocr-formulas' catalogue entries
// (https://github.com/CathalByrneGit/ocr-formulas): pinned model files and
// the named pipeline that runs them. ocrkit's model list is built from
// them; nothing about a model is written in Go.

// Formula is one formulas/<id>.json.
type Formula struct {
	Schema     int
	ID         string
	Version    string
	License    string
	Repository string
	Revision   string
	Pipeline   string
	Display    *Display
	Artifacts  map[string]Artifact
	Presets    map[string]Preset
}

// Display is how a formula is shown. It never changes behaviour.
type Display struct {
	Family, Variant, Languages, Note string
}

// Artifact is one pinned file of a formula.
type Artifact struct {
	Repository string // empty: the formula's
	Revision   string
	Path       string
	SHA256     string
	Size       int64 // 0: not recorded
}

// Preset is a named review threshold.
type Preset struct{ Threshold float64 }

// Verification is a runtime's review record of one formula version
// (verification/<runtime>.json).
type Verification struct {
	Version string
	Date    string
	Score   string // "N/M" expected strings found; empty when not scored
	Note    string
}

// Ref returns the artifact's file reference.
func (f *Formula) Ref(role string) Ref {
	a := f.Artifacts[role]
	return Ref{Repo: a.repo(f), Path: a.Path}
}

func (a Artifact) repo(f *Formula) string {
	if a.Repository != "" {
		return a.Repository
	}
	return f.Repository
}

func (a Artifact) rev(f *Formula) string {
	if a.Revision != "" {
		return a.Revision
	}
	return f.Revision
}

var (
	idRe       = regexp.MustCompile(`^[a-z][a-z0-9-]*$`)
	versionRe  = regexp.MustCompile(`^[0-9]+\.[0-9]+\.[0-9]+$`)
	licenseRe  = regexp.MustCompile(`^[A-Za-z0-9.+-]+$`)
	repoRe     = regexp.MustCompile(`^[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+$`)
	revRe      = regexp.MustCompile(`^[a-f0-9]{40}$`)
	shaRe      = regexp.MustCompile(`^[a-f0-9]{64}$`)
	pathRe     = regexp.MustCompile(`^([A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.(onnx|npy|yml|json|txt)$`)
	scoreRe    = regexp.MustCompile(`^[0-9]+/[0-9]+$`)
	dateRe     = regexp.MustCompile(`^[0-9]{4}-[0-9]{2}(-[0-9]{2})?$`)
	errNotJSON = errors.New("not a JSON object")
)

// pipelineRoles lists the artifact roles of the pipelines whose files are
// fixed by the contract. Other pipelines are read but not checked by role.
var pipelineRoles = map[string][]string{
	"paddle-page-v1": {"config", "detector", "network"},
	"paddle-ctc-v1":  {"config", "network"},
	"rel2-lines-v1":  {"glyphs", "network"},
}

// object reads one JSON object, rejecting duplicate keys and any key not
// in required or optional, and requiring every key in required.
func object(raw []byte, required, optional []string) (map[string]json.RawMessage, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	if t, err := dec.Token(); err != nil || t != json.Delim('{') {
		return nil, errNotJSON
	}
	out := map[string]json.RawMessage{}
	for dec.More() {
		t, err := dec.Token()
		if err != nil {
			return nil, err
		}
		k := t.(string)
		if _, dup := out[k]; dup {
			return nil, fmt.Errorf("duplicate key %q", k)
		}
		var v json.RawMessage
		if err := dec.Decode(&v); err != nil {
			return nil, err
		}
		out[k] = v
	}
	if _, err := dec.Token(); err != nil {
		return nil, err
	}
	if _, err := dec.Token(); err != io.EOF {
		return nil, errors.New("data after the object")
	}
	if required != nil || optional != nil {
		for k := range out {
			if !contains(required, k) && !contains(optional, k) {
				return nil, fmt.Errorf("unknown field %q", k)
			}
		}
		for _, k := range required {
			if _, ok := out[k]; !ok {
				return nil, fmt.Errorf("missing field %q", k)
			}
		}
	}
	return out, nil
}

func contains(s []string, k string) bool {
	for _, x := range s {
		if x == k {
			return true
		}
	}
	return false
}

// str decodes a JSON string matching re (nil: any non-empty string).
func str(raw json.RawMessage, name string, re *regexp.Regexp) (string, error) {
	var s string
	if err := json.Unmarshal(raw, &s); err != nil {
		return "", fmt.Errorf("%s: not a string", name)
	}
	if s == "" || re != nil && !re.MatchString(s) {
		return "", fmt.Errorf("%s: invalid value %q", name, s)
	}
	return s, nil
}

// ParseFormula reads and validates one formula. The file's name must be
// <id>.json; pass it as name.
func ParseFormula(name string, data []byte) (*Formula, error) {
	f, err := parseFormula(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", name, err)
	}
	if path.Base(name) != f.ID+".json" {
		return nil, fmt.Errorf("%s: id %q does not match the file name", name, f.ID)
	}
	return f, nil
}

func parseFormula(data []byte) (*Formula, error) {
	top := []string{"schema", "id", "version", "license", "repository", "revision", "pipeline", "artifacts", "presets"}
	o, err := object(data, nil, nil)
	if err != nil {
		return nil, err
	}
	f := &Formula{}
	if err := json.Unmarshal(o["schema"], &f.Schema); err != nil || (f.Schema != 1 && f.Schema != 2) {
		return nil, fmt.Errorf("unsupported schema %s", o["schema"])
	}
	var optional []string
	if f.Schema == 2 {
		optional = []string{"display"}
	}
	if o, err = object(data, top, optional); err != nil {
		return nil, err
	}
	for _, s := range []struct {
		dst  *string
		name string
		re   *regexp.Regexp
	}{{&f.ID, "id", idRe}, {&f.Version, "version", versionRe}, {&f.License, "license", licenseRe},
		{&f.Repository, "repository", repoRe}, {&f.Revision, "revision", revRe}, {&f.Pipeline, "pipeline", idRe}} {
		if *s.dst, err = str(o[s.name], s.name, s.re); err != nil {
			return nil, err
		}
	}
	if raw, ok := o["display"]; ok {
		d, err := object(raw, []string{"family"}, []string{"variant", "languages", "note"})
		if err != nil {
			return nil, fmt.Errorf("display: %w", err)
		}
		f.Display = &Display{}
		for k, dst := range map[string]*string{"family": &f.Display.Family, "variant": &f.Display.Variant,
			"languages": &f.Display.Languages, "note": &f.Display.Note} {
			if raw, ok := d[k]; ok {
				if *dst, err = str(raw, "display."+k, nil); err != nil {
					return nil, err
				}
			}
		}
	}
	arts, err := object(o["artifacts"], nil, nil)
	if err != nil {
		return nil, fmt.Errorf("artifacts: %w", err)
	}
	if want, fixed := pipelineRoles[f.Pipeline]; fixed {
		var got []string
		for k := range arts {
			got = append(got, k)
		}
		sort.Strings(got)
		if strings.Join(got, ",") != strings.Join(want, ",") {
			return nil, fmt.Errorf("artifacts: %s takes %s, not %s", f.Pipeline, strings.Join(want, ", "), strings.Join(got, ", "))
		}
	}
	f.Artifacts = map[string]Artifact{}
	for role, raw := range arts {
		a, err := parseArtifact(f, role, raw)
		if err != nil {
			return nil, fmt.Errorf("artifacts.%s: %w", role, err)
		}
		f.Artifacts[role] = a
	}
	if f.Pipeline == "paddle-page-v1" || f.Pipeline == "paddle-ctc-v1" {
		if ext := path.Ext(f.Artifacts["config"].Path); ext != ".yml" && ext != ".txt" {
			return nil, fmt.Errorf("artifacts.config: %s takes a .yml or .txt character list", f.Pipeline)
		}
	}
	presets, err := object(o["presets"], nil, nil)
	if err != nil {
		return nil, fmt.Errorf("presets: %w", err)
	}
	if _, ok := presets["default"]; !ok {
		return nil, errors.New("presets: missing default")
	}
	f.Presets = map[string]Preset{}
	for name, raw := range presets {
		if !idRe.MatchString(name) {
			return nil, fmt.Errorf("presets: invalid name %q", name)
		}
		p, err := object(raw, []string{"threshold"}, nil)
		if err != nil {
			return nil, fmt.Errorf("presets.%s: %w", name, err)
		}
		var t float64
		if err := json.Unmarshal(p["threshold"], &t); err != nil || !(t > 0 && t < 1) {
			return nil, fmt.Errorf("presets.%s: threshold must be strictly between 0 and 1", name)
		}
		f.Presets[name] = Preset{t}
	}
	return f, nil
}

func parseArtifact(f *Formula, role string, raw json.RawMessage) (Artifact, error) {
	var a Artifact
	req := []string{"path", "sha256"}
	if role == "detector" && f.Pipeline == "paddle-page-v1" {
		req = append(req, "repository", "revision") // only it names its own source
	}
	var opt []string
	if f.Schema == 2 {
		opt = []string{"size"}
	}
	o, err := object(raw, req, opt)
	if err != nil {
		return a, err
	}
	if a.Path, err = str(o["path"], "path", pathRe); err != nil {
		return a, err
	}
	if a.SHA256, err = str(o["sha256"], "sha256", shaRe); err != nil {
		return a, err
	}
	if raw, ok := o["repository"]; ok {
		if a.Repository, err = str(raw, "repository", repoRe); err != nil {
			return a, err
		}
		if a.Revision, err = str(o["revision"], "revision", revRe); err != nil {
			return a, err
		}
	}
	if raw, ok := o["size"]; ok {
		var n float64
		if err := json.Unmarshal(raw, &n); err != nil || n < 1 || n != math.Trunc(n) || n > 1<<53 {
			return a, errors.New("size: must be a positive whole number of bytes")
		}
		a.Size = int64(n)
	}
	return a, nil
}

// ParseVerification reads a verification/<runtime>.json.
func ParseVerification(data []byte) (map[string]Verification, error) {
	o, err := object(data, nil, nil)
	if err != nil {
		return nil, fmt.Errorf("verification: %w", err)
	}
	out := map[string]Verification{}
	for id, raw := range o {
		if !idRe.MatchString(id) {
			return nil, fmt.Errorf("verification: invalid id %q", id)
		}
		e, err := object(raw, []string{"version", "date", "score"}, []string{"note"})
		if err != nil {
			return nil, fmt.Errorf("verification.%s: %w", id, err)
		}
		var v Verification
		if v.Version, err = str(e["version"], "version", versionRe); err != nil {
			return nil, fmt.Errorf("verification.%s: %w", id, err)
		}
		if v.Date, err = str(e["date"], "date", dateRe); err != nil {
			return nil, fmt.Errorf("verification.%s: %w", id, err)
		}
		if string(e["score"]) != "null" {
			if v.Score, err = str(e["score"], "score", scoreRe); err != nil {
				return nil, fmt.Errorf("verification.%s: %w", id, err)
			}
		}
		if raw, ok := e["note"]; ok {
			if v.Note, err = str(raw, "note", nil); err != nil {
				return nil, fmt.Errorf("verification.%s: %w", id, err)
			}
		}
		out[id] = v
	}
	return out, nil
}

// Snapshot is a catalogue as ocrkit reads it: every formula and ocrkit's
// verification records.
type Snapshot struct {
	Source   string // where it came from: "built in" or a commit
	Formulas map[string]*Formula
	Verified map[string]Verification
}

// ReadSnapshot reads formulas/*.json and verification/ocrkit.json from
// fsys. Every formula must be valid, and two formulas may not pin one file
// differently.
func ReadSnapshot(fsys fs.FS, source string) (*Snapshot, error) {
	names, err := fs.Glob(fsys, "formulas/*.json")
	if err != nil {
		return nil, err
	}
	if len(names) == 0 {
		return nil, errors.New("catalogue has no formulas")
	}
	s := &Snapshot{Source: source, Formulas: map[string]*Formula{}}
	// One path may be pinned at several revisions as long as the bytes are
	// the same: equal hash, and equal size where both give one.
	type pin struct {
		sha  string
		size int64
	}
	pins := map[string]pin{}
	for _, n := range names {
		b, err := fs.ReadFile(fsys, n)
		if err != nil {
			return nil, err
		}
		f, err := ParseFormula(n, b)
		if err != nil {
			return nil, err
		}
		for _, a := range f.Artifacts {
			k, p := a.repo(f)+"/"+a.Path, pin{a.SHA256, a.Size}
			if q, seen := pins[k]; seen {
				if q.sha != p.sha || (q.size != 0 && p.size != 0 && q.size != p.size) {
					return nil, fmt.Errorf("%s: %s is pinned differently by another formula", n, k)
				}
				if p.size == 0 {
					p.size = q.size
				}
			}
			pins[k] = p
		}
		s.Formulas[f.ID] = f
	}
	b, err := fs.ReadFile(fsys, "verification/ocrkit.json")
	if err != nil {
		return nil, err
	}
	if s.Verified, err = ParseVerification(b); err != nil {
		return nil, err
	}
	return s, nil
}
