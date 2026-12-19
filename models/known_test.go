package models

import (
	"reflect"
	"testing"

	"github.com/CathalByrneGit/ocrkit/hub"
)

func TestKnownLayoutEntry(t *testing.T) {
	var got []KnownModel
	for _, k := range KnownModels {
		if k.Kind == "layout" {
			got = append(got, k)
		}
	}
	if len(got) != 1 || got[0].Repo != PleiasRepo || !reflect.DeepEqual(got[0].Patterns, []string{"rel2.onnx", "rel2_gemb.npy"}) {
		t.Fatalf("layout entries %+v", got)
	}
}

func TestTableModelMissing(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	_, err := s.TableModel()
	want := "Pleias tables need rel2: run ocrkit models install PleIAs/Pleias-OCR -p rel2.onnx -p rel2_gemb.npy"
	if err == nil || err.Error() != want {
		t.Fatalf("got %v, want %q", err, want)
	}
}

func TestInstalledSetsSkipsTableModel(t *testing.T) {
	in := &Installed{Repo: PleiasRepo, Files: []hub.File{{Path: "onnx/rel2.onnx", Size: 13e6}, {Path: "onnx/rel2_gemb.npy"}, {Path: "onnx/vocabs.json"}},
		Models: []ModelCheck{{Path: "onnx/rel2.onnx", Compatible: true, Outputs: []string{"cls[N,T,25]"}}}}
	if sets := installedSets(in); len(sets) != 0 {
		t.Fatalf("table model offered as a reader: %+v", sets)
	}
}
