package models

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// fakeEntry lays every file of a catalogue entry out in the cache at its
// pinned size and records it in the manifest, as a download would.
func fakeEntry(t *testing.T, s *Store, id string) {
	t.Helper()
	e, ok := LookupEntry(id)
	if !ok {
		t.Fatalf("no entry %s", id)
	}
	for _, r := range e.Files() {
		p := knownFiles[r.Repo+"/"+r.Path]
		cp := s.cachePath(r.Repo, r.Path)
		os.MkdirAll(filepath.Dir(cp), 0o755)
		if err := os.WriteFile(cp, make([]byte, p.Size), 0o644); err != nil {
			t.Fatal(err)
		}
		s.recordFile(r.Repo, p.Rev, p.File)
	}
}

func setByID(sets []Set, id string) (Set, bool) {
	for _, s := range sets {
		if s.ID == id {
			return s, true
		}
	}
	return Set{}, false
}

func TestSetsCatalogueFirst(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	m := s.readManifest()
	m["someone/crnn"] = &Installed{Repo: "someone/crnn", Files: []hub.File{{Path: "rec.onnx"}, {Path: "dict.txt"}}}
	s.writeManifest(m)
	sets := s.Sets()
	if sets[0].ID != DefaultModel || sets[0].Kind != "catalogue" || sets[0].Name != "PaddleOCR v3 · English" || !sets[0].Reviewed ||
		sets[0].Family != "PaddleOCR v3" || sets[0].Variant != "English" || sets[0].Score != "29/29" {
		t.Fatalf("first set: %+v", sets[0])
	}
	last := sets[len(sets)-1]
	if last.Kind != "installed" || last.Reviewed {
		t.Fatalf("installed set: %+v", last)
	}
	if v6, _ := setByID(sets, "ppocr-v6-small"); v6.Size != 21159378+150579+9880512 || v6.Ready {
		t.Errorf("v6 small: %+v", v6)
	}
}

func TestInstalledCatalogueReaderNotDuplicated(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	e, _ := LookupEntry("ppocr-v6-tiny")
	for _, r := range []Ref{e.Rec, *e.Config} { // installed from search: the reader repo only
		p := knownFiles[r.Repo+"/"+r.Path]
		cp := s.cachePath(r.Repo, r.Path)
		os.MkdirAll(filepath.Dir(cp), 0o755)
		os.WriteFile(cp, make([]byte, p.Size), 0o644)
		s.recordFile(r.Repo, p.Rev, p.File)
	}
	sets := s.Sets()
	for _, st := range sets {
		if st.Kind == "installed" && st.Rec == e.Rec.String() {
			t.Errorf("catalogue reader listed again as installed: %+v", st)
		}
	}
	if st, _ := setByID(sets, "ppocr-v6-tiny"); st.Ready {
		t.Error("ready without its line finder")
	}
	for _, in := range s.Others() {
		if in.Repo == e.Rec.Repo {
			t.Errorf("catalogue-only repo in Others: %s", in.Repo)
		}
	}
	fakeEntry(t, s, "ppocr-v6-tiny")
	if ok, where := s.ModelReady("ppocr-v6-tiny"); !ok || where != "cache" {
		t.Errorf("ModelReady = %v %q", ok, where)
	}
}

func TestRemoveModelKeepsSharedFiles(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	fakeEntry(t, s, "ppocr-v5-english")
	fakeEntry(t, s, "ppocr-v5-latin")
	det, _ := LookupEntry("ppocr-v5-english")
	detPath := s.cachePath(det.Det.Repo, det.Det.Path)
	if err := s.RemoveModel("ppocr-v5-english"); err != nil {
		t.Fatal(err)
	}
	if ok, _ := s.ModelReady("ppocr-v5-english"); ok {
		t.Error("english still ready")
	}
	if ok, _ := s.ModelReady("ppocr-v5-latin"); !ok {
		t.Error("removing english broke latin: the shared line finder must stay")
	}
	if _, err := os.Stat(detPath); err != nil {
		t.Errorf("shared line finder removed: %v", err)
	}
	if err := s.RemoveModel("ppocr-v5-latin"); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(detPath); !os.IsNotExist(err) {
		t.Errorf("line finder left behind: %v", err)
	}
	if len(s.List()) != 0 {
		t.Errorf("manifest still lists: %+v", s.List())
	}
	if err := s.RemoveModel("ppocr-v5-latin"); err == nil || !strings.Contains(err.Error(), "not downloaded") {
		t.Errorf("second remove: %v", err)
	}
}

func TestResolveInstalledSetStillWorks(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	m := s.readManifest()
	m["someone/crnn"] = &Installed{Repo: "someone/crnn", Files: []hub.File{{Path: "rec.onnx"}, {Path: "dict.txt"}}}
	s.writeManifest(m)
	r, err := s.Resolve(Spec{Model: "hf:someone/crnn/rec.onnx"})
	if err != nil || r.Rec.Repo != "someone/crnn" || r.Dict == nil || r.Dict.Path != "dict.txt" {
		t.Fatalf("%+v %v", r, err)
	}
	r, err = s.Resolve(Spec{Model: "ppocr-v6-small"})
	if err != nil || r.Rec.Repo != "PaddlePaddle/PP-OCRv6_small_rec_onnx" || r.Det.Repo != "PaddlePaddle/PP-OCRv6_small_det_onnx" || r.Conf == nil {
		t.Fatalf("catalogue: %+v %v", r, err)
	}
}

func TestResolveOfflineNotDownloaded(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	_, err := s.Engine(Spec{Model: "ppocr-v6-small"})
	if err == nil || !strings.Contains(err.Error(), "PaddleOCR v6 · Small is not downloaded") || !strings.Contains(err.Error(), "ocrkit models pull ppocr-v6-small") {
		t.Fatalf("err = %v", err)
	}
	if _, err := s.Resolve(Spec{Model: "nope"}); err == nil || !strings.Contains(err.Error(), "ocrkit models list") {
		t.Errorf("unknown: %v", err)
	}
}

func TestTableModelOfflineError(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	if _, err := s.TableModel(); !errors.Is(err, ErrNoTableModel) {
		t.Fatalf("err = %v", err)
	}
	if !strings.Contains(ErrNoTableModel.Error(), "ocrkit models pull pleias-tables") {
		t.Errorf("message: %v", ErrNoTableModel)
	}
}

func TestInstalledSetsSkipsTableModel(t *testing.T) {
	in := &Installed{Repo: PleiasRepo, Files: []hub.File{{Path: "onnx/rel2.onnx", Size: 13e6}, {Path: "onnx/rel2_gemb.npy"}, {Path: "onnx/vocabs.json"}},
		Models: []ModelCheck{{Path: "onnx/rel2.onnx", Compatible: true, Outputs: []string{"cls[N,T,25]"}}}}
	if sets := installedSets(in); len(sets) != 0 {
		t.Fatalf("table model offered as a reader: %+v", sets)
	}
}

// A catalogue repository installed from search before the catalogue existed
// keeps extra files (inference.json, a line finder's inference.yml): with no
// model of its own beyond the catalogue's it is not an "other model".
func TestOthersSkipsCatalogueRepoLeftovers(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	fakeEntry(t, s, "ppocr-v6-tiny")
	m := s.readManifest()
	m["PaddlePaddle/PP-OCRv6_tiny_rec_onnx"].Files = append(m["PaddlePaddle/PP-OCRv6_tiny_rec_onnx"].Files, hub.File{Path: "inference.json", Size: 108959})
	m["PaddlePaddle/PP-OCRv6_tiny_det_onnx"].Files = append(m["PaddlePaddle/PP-OCRv6_tiny_det_onnx"].Files, hub.File{Path: "inference.yml", Size: 883})
	// a catalogue repo with a model of its own beyond the catalogue's still counts
	m["monkt/paddleocr-onnx"] = &Installed{Repo: "monkt/paddleocr-onnx", Files: []hub.File{{Path: "detection/v5/det.onnx", Size: 3}}}
	s.writeManifest(m)
	var got []string
	for _, in := range s.Others() {
		got = append(got, in.Repo)
	}
	if len(got) != 1 || got[0] != "monkt/paddleocr-onnx" {
		t.Fatalf("Others = %v", got)
	}
}

// An ID copied from 'models install' or the old known-models list, naming
// a catalogue reader installed from search, still resolves.
func TestResolveCatalogueReaderID(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	e, _ := LookupEntry("ppocr-v6-tiny")
	for _, r := range []Ref{e.Rec, *e.Config} {
		p := knownFiles[r.Repo+"/"+r.Path]
		s.recordFile(r.Repo, p.Rev, p.File)
	}
	r, err := s.Resolve(Spec{Model: e.Rec.String()})
	if err != nil || r.Rec != e.Rec || r.Conf == nil || r.Conf.Path != "inference.yml" {
		t.Fatalf("%+v %v", r, err)
	}
}

func TestRemoveTables(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	for _, r := range tableRefs() {
		p := knownFiles[r.Repo+"/"+r.Path]
		cp := s.cachePath(r.Repo, r.Path)
		os.MkdirAll(filepath.Dir(cp), 0o755)
		os.WriteFile(cp, make([]byte, p.Size), 0o644)
		s.recordFile(r.Repo, p.Rev, p.File)
	}
	if ok, _ := s.ModelReady(TablesID); !ok {
		t.Fatal("tables not ready")
	}
	if err := s.RemoveModel(TablesID); err != nil {
		t.Fatal(err)
	}
	if ok, _ := s.ModelReady(TablesID); ok || len(s.List()) != 0 {
		t.Errorf("tables still there: %+v", s.List())
	}
}

func TestPullModelOfflineNamesModel(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	err := s.PullModel("ppocr-v6-small")
	if err == nil || !strings.Contains(err.Error(), "PaddleOCR v6 · Small is not downloaded (offline mode)") || strings.Contains(err.Error(), "inference") {
		t.Fatalf("err = %v", err)
	}
}
