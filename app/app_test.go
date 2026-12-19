package app

import (
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/models"
)

func TestSettingsLayoutNormalised(t *testing.T) {
	for in, want := range map[string]string{"": "", "builtin": "", "pleias": "pleias", "bogus": ""} {
		s := Settings{Layout: in}
		if got := s.Resolved().Layout; got != want {
			t.Errorf("Layout %q resolved to %q, want %q", in, got, want)
		}
	}
}

func TestProcessPleiasMissingModel(t *testing.T) {
	store := &models.Store{Dir: t.TempDir(), Offline: true}
	pages := 0
	_, err := Process(store, Request{
		Data:     []byte("not an image"),
		Spec:     models.Spec{Model: "english"},
		Settings: &Settings{Layout: "pleias"},
		Progress: func(int, int) { pages++ },
	})
	if err == nil || !strings.Contains(err.Error(), "ocrkit models install PleIAs/Pleias-OCR -p rel2.onnx -p rel2_gemb.npy") {
		t.Fatalf("got %v", err)
	}
	if pages != 0 {
		t.Fatalf("%d pages read before the error", pages)
	}
}
