package models

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// fakePack lays a pack's files out in the cache at their pinned sizes and
// records them in the manifest, as a download would.
func fakePack(t *testing.T, s *Store, name string) {
	t.Helper()
	p, _ := LookupPack(name)
	m := s.readManifest()
	in := m[packRepo]
	if in == nil {
		in = &Installed{Repo: packRepo, Revision: packRevision}
		m[packRepo] = in
	}
	for _, r := range p.Files() {
		f := knownFiles[r.Repo+"/"+r.Path].File
		cp := s.cachePath(r.Repo, r.Path)
		os.MkdirAll(filepath.Dir(cp), 0o755)
		if err := os.WriteFile(cp, make([]byte, f.Size), 0o644); err != nil {
			t.Fatal(err)
		}
		seen := false
		for _, x := range in.Files {
			seen = seen || x.Path == f.Path
		}
		if !seen {
			in.Files = append(in.Files, f)
			in.Models = append(in.Models, ModelCheck{Path: f.Path, Compatible: true})
		}
	}
	s.writeManifest(m)
}

func manifestPaths(s *Store) map[string]bool {
	out := map[string]bool{}
	if in := s.readManifest()[packRepo]; in != nil {
		for _, f := range in.Files {
			out[f.Path] = true
		}
		for _, c := range in.Models {
			out["model:"+c.Path] = true
		}
	}
	return out
}

func TestRemovePack(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	fakePack(t, s, "english")
	fakePack(t, s, "greek")
	if ok, _ := s.PackStatus("greek"); !ok {
		t.Fatal("greek should be ready before removal")
	}

	if err := s.RemovePack("greek"); err != nil {
		t.Fatal(err)
	}
	if ok, _ := s.PackStatus("greek"); ok {
		t.Error("greek still ready after removal")
	}
	if ok, _ := s.PackStatus("english"); !ok {
		t.Error("removing greek broke english: the shared detector must stay")
	}
	got := manifestPaths(s)
	if got["languages/greek/rec.onnx"] || got["languages/greek/dict.txt"] || got["model:languages/greek/rec.onnx"] {
		t.Errorf("greek files still in the manifest: %v", got)
	}
	if !got[packDet] || !got["languages/english/rec.onnx"] {
		t.Errorf("english files gone from the manifest: %v", got)
	}

	// The last pack takes the shared detector with it, and the repo entry.
	if err := s.RemovePack("english"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(s.cachePath(packRepo, packDet)); !os.IsNotExist(err) {
		t.Errorf("detector left behind with no pack using it: %v", err)
	}
	if _, ok := s.readManifest()[packRepo]; ok {
		t.Error("empty pack repo still listed as installed")
	}
}

func TestRemovePackErrors(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	if err := s.RemovePack("klingon"); err == nil {
		t.Error("unknown pack: want an error")
	}
	if err := s.RemovePack("thai"); err == nil {
		t.Error("pack not downloaded: want an error")
	}
}

// Other files the user installed from the pack repo survive a pack removal.
func TestRemovePackKeepsOtherFiles(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	fakePack(t, s, "english")
	m := s.readManifest()
	m[packRepo].Files = append(m[packRepo].Files, hub.File{Path: "detection/v5/det.onnx", Size: 3})
	s.writeManifest(m)
	if err := s.RemovePack("english"); err != nil {
		t.Fatal(err)
	}
	if !manifestPaths(s)["detection/v5/det.onnx"] {
		t.Error("a user-installed file was dropped from the manifest")
	}
}
