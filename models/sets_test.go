package models

import (
	"testing"

	"github.com/CathalByrneGit/ocrkit/hub"
)

func TestInstalledSets(t *testing.T) {
	in := &Installed{Repo: "someone/crnn", Files: []hub.File{
		{Path: "README.md"}, {Path: "config.json"}, {Path: "model.onnx", Size: 8e6},
		{Path: "other/rec_v2.onnx"}, {Path: "other/keys_v2.txt"}, {Path: "requirements.txt"},
		{Path: "det/db.onnx"},
	}, Models: []ModelCheck{
		{Path: "model.onnx", Compatible: false, Unsupported: []string{"LSTM"}, Outputs: []string{"logits[N,T,127]"}},
		{Path: "other/rec_v2.onnx", Compatible: true, Outputs: []string{"out[N,T,96]"}},
		{Path: "det/db.onnx", Compatible: true, Outputs: []string{"maps[N,1,H,W]"}},
	}}
	sets := installedSets(in)
	if len(sets) != 2 {
		t.Fatalf("sets: %+v", sets)
	}
	by := map[string]Set{}
	for _, s := range sets {
		by[s.Rec] = s
	}
	m := by["hf:someone/crnn/model.onnx"]
	// LSTM is supported now, so the recorded check is overridden
	if !m.Compatible || m.Config != "hf:someone/crnn/config.json" || m.Det != "hf:someone/crnn/det/db.onnx" {
		t.Errorf("model.onnx: %+v", m)
	}
	o := by["hf:someone/crnn/other/rec_v2.onnx"]
	if o.Dict != "hf:someone/crnn/other/keys_v2.txt" {
		t.Errorf("rec_v2 dict: %+v", o)
	}
}

// TestInstalledSetsPerModelVocab covers a Pleias-OCR-like repo: several
// recognisers sharing one vocabs.json, two detectors, a root config.json
// without characters.
func TestInstalledSetsPerModelVocab(t *testing.T) {
	in := &Installed{Repo: "org/ocr", Files: []hub.File{
		{Path: "config.json"}, {Path: "onnx/manifest.json"}, {Path: "onnx/vocabs.json"},
		{Path: "onnx/det.onnx"}, {Path: "onnx/det_music.onnx"}, {Path: "onnx/rec_base.onnx"}, {Path: "onnx/rec_world.onnx"},
	}, Models: []ModelCheck{
		{Path: "onnx/det.onnx", Compatible: true, Outputs: []string{"seg[B,1,Ho,Wo]", "dist[B,2,Ho,Wo]"}},
		{Path: "onnx/det_music.onnx", Compatible: true, Outputs: []string{"seg[B,1,Ho,Wo]"}},
		{Path: "onnx/rec_base.onnx", Compatible: true, Outputs: []string{"lg[B,T,2595]", "ln[B]"}},
		{Path: "onnx/rec_world.onnx", Compatible: true, Outputs: []string{"lg[B,T,3369]", "ln[B]"}},
	}}
	sets := installedSets(in)
	if len(sets) != 2 {
		t.Fatalf("sets: %+v", sets)
	}
	for _, s := range sets {
		if s.Config != "hf:org/ocr/onnx/vocabs.json" || s.Det != "hf:org/ocr/onnx/det.onnx" {
			t.Errorf("%s: config %s det %s", s.Rec, s.Config, s.Det)
		}
	}
}

func TestResolveOverrides(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	r, err := s.Resolve(Spec{Model: "latin"})
	if err != nil || r.Rec.Path != "languages/latin/rec.onnx" || r.Dict == nil {
		t.Fatalf("pack: %+v %v", r, err)
	}
	r, err = s.Resolve(Spec{Model: "latin", Det: "/tmp/det.onnx"})
	if err != nil || r.Det.Local != "/tmp/det.onnx" || r.Rec.Path != "languages/latin/rec.onnx" {
		t.Errorf("det override: %+v %v", r, err)
	}
	// a different recogniser does not inherit the pack's characters
	r, _ = s.Resolve(Spec{Model: "latin", Rec: "/tmp/rec.onnx"})
	if r.Dict != nil {
		t.Errorf("rec override kept dict: %+v", r.Dict)
	}
	if _, err := s.Resolve(Spec{Model: "nope"}); err == nil {
		t.Error("unknown model: want error")
	}
}

// A PaddlePaddle 3 export ships inference.json (the program graph) beside
// inference.yml (the config with the character list): the YAML is the config.
func TestNearestConfigPrefersYAML(t *testing.T) {
	files := []hub.File{{Path: "inference.json"}, {Path: "inference.yml"}, {Path: "inference.onnx"}}
	f, ok := nearestConfig("inference.onnx", files)
	if !ok || f.Path != "inference.yml" {
		t.Errorf("config = %q, want inference.yml", f.Path)
	}
	// a lone <model>.json is still used
	f, ok = nearestConfig("model.onnx", []hub.File{{Path: "model.json"}, {Path: "model.onnx"}})
	if !ok || f.Path != "model.json" {
		t.Errorf("config = %q, want model.json", f.Path)
	}
}
