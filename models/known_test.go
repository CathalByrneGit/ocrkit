package models

import (
	"reflect"
	"testing"
)

func TestKnownLayoutEntry(t *testing.T) {
	var got []KnownModel
	for _, k := range KnownModels {
		if k.Kind == "layout" {
			got = append(got, k)
		}
	}
	if len(got) != 1 || got[0].Repo != PleiasRepo || !reflect.DeepEqual(got[0].Patterns, []string{"rel2*"}) {
		t.Fatalf("layout entries %+v", got)
	}
}

func TestTableModelMissing(t *testing.T) {
	s := &Store{Dir: t.TempDir(), Offline: true}
	_, err := s.TableModel()
	want := "Pleias tables need rel2: run ocrkit models install PleIAs/Pleias-OCR -p 'rel2*'"
	if err == nil || err.Error() != want {
		t.Fatalf("got %v, want %q", err, want)
	}
}
