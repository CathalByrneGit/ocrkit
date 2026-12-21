package app

import (
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func TestPipelineDefaults(t *testing.T) {
	d := PipelineDefaults(ocr.PaddlePageV1, 0.8)
	if d.MaxSide != 1280 || d.Thresh != 0.3 || d.BoxThresh != 0.5 || d.UnclipRatio != 1.5 || d.DPI != 150 || d.MinConfidence != 0 || d.ReviewBelow != 0.8 {
		t.Fatalf("paddle-page-v1 defaults: %+v", d)
	}
	if got := PipelineDefaults("", 0.8); got != DefaultSettings() {
		t.Fatalf("ocrkit's own pipeline: %+v", got)
	}
	s := (&Settings{MaxSide: 2000}).withDefaultsFrom(d)
	if s.MaxSide != 2000 || s.BoxThresh != 0.5 {
		t.Fatalf("a set field must win, others take the pipeline's: %+v", s)
	}
}

func TestForModelTreatsGenericDefaultsAsUnset(t *testing.T) {
	d := PipelineDefaults(ocr.PaddlePageV1, 0.8)
	ui := DefaultSettings() // what the web UI sends untouched
	ui.BoxThresh = 0.7
	got := ui.forModel(d)
	if got.MaxSide != 1280 || got.UnclipRatio != 1.5 || got.MinConfidence != 0 || got.DPI != 150 || got.BoxThresh != 0.7 {
		t.Fatalf("%+v", got)
	}
	if got := ui.forModel(DefaultSettings()); got != ui.withDefaults() {
		t.Fatalf("ocrkit's own pipeline changed: %+v", got)
	}
}
