package models

import (
	"path"
	"regexp"
	"strings"
)

// Choice is an installed file that can fill one slot of the OCR pipeline.
type Choice struct {
	Ref         string   `json:"ref"` // pass as Spec.Det / Rec / Dict
	Repo        string   `json:"repo"`
	Path        string   `json:"path"`
	Size        int64    `json:"size"`
	Role        string   `json:"role"` // det, rec, dict, or "" when unknown
	Compatible  bool     `json:"compatible"`
	Unsupported []string `json:"unsupported,omitempty"`
}

var (
	detName  = regexp.MustCompile(`(?i)(^|[^a-z])(det|detect|detection|dbnet|db)([^a-z]|$)`)
	recName  = regexp.MustCompile(`(?i)(^|[^a-z])(rec|recog|recognition|ctc|svtr|crnn)([^a-z]|$)`)
	dictName = regexp.MustCompile(`(?i)(dict|charset|keys|vocab|alphabet)`)
)

// Role guesses a file's pipeline slot from its path.
func Role(p string) string {
	switch {
	case strings.HasSuffix(p, ".txt"):
		if dictName.MatchString(path.Base(p)) || strings.Contains(p, "languages/") {
			return "dict"
		}
		return ""
	case !strings.HasSuffix(p, ".onnx"):
		return ""
	case detName.MatchString(p):
		return "det"
	case recName.MatchString(p):
		return "rec"
	}
	return ""
}

// Choices lists installed ONNX models and dictionaries, for picking the
// detection model, recognition model and dictionary separately.
func (s *Store) Choices() []Choice {
	var out []Choice
	for _, in := range s.List() {
		checks := map[string]ModelCheck{}
		for _, c := range in.Models {
			checks[c.Path] = c
		}
		for _, f := range in.Files {
			if !strings.HasSuffix(f.Path, ".onnx") && !strings.HasSuffix(f.Path, ".txt") {
				continue
			}
			c := Choice{Ref: Ref{Repo: in.Repo, Path: f.Path}.String(), Repo: in.Repo, Path: f.Path, Size: f.Size, Role: Role(f.Path), Compatible: true}
			if chk, ok := checks[f.Path]; ok {
				c.Compatible, c.Unsupported = chk.Compatible, chk.Unsupported
			}
			out = append(out, c)
		}
	}
	return out
}

// Describe names the models a spec resolves to, for display.
func (sp Spec) Describe() (det, rec, dict string) {
	d, r, k, err := sp.Resolve()
	if err != nil {
		return "", "", ""
	}
	return d.String(), r.String(), k.String()
}
