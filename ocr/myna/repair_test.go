package myna

import (
	"os"
	"slices"
	"testing"
)

type refReading struct {
	Seq, Out []string
	CS, XS   []float64
	FR       []int
	TopV     []float32 `json:"topv"`
	TopI     []int64   `json:"topi"`
	OutCS    []float64 `json:"outcs"`
	OutXS    []float64 `json:"outxs"`
	OutFR    []int     `json:"outfr"`
}

func TestRepairsMatchMyna(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to the Myna model directory")
	}
	var ref struct {
		CJK, Hangul []refReading
		Lines       []struct{ In, Out string }
		Pages       []struct{ In, Out []string }
	}
	load(t, "testdata/repair_ops.json", &ref)
	rec, err := openReader(dir, "rec_topk_C", "meta_C")
	if err != nil {
		t.Fatal(err)
	}
	lm, err := openCharLM(dir)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range ref.CJK {
		g := glyphs{chars: slices.Clone(c.Seq), confs: c.CS, frames: c.FR, xs: make([]float64, len(c.Seq))}
		lm.fix(&g, frames{value: c.TopV, class: c.TopI, k: 4}, rec.chars)
		if !slices.Equal(g.chars, c.Out) {
			t.Errorf("cjk %d: %q from %q, want %q", i, g.chars, c.Seq, c.Out)
		}
	}
	for i, c := range ref.Hangul {
		g := glyphs{chars: slices.Clone(c.Seq), confs: slices.Clone(c.CS), frames: slices.Clone(c.FR), xs: slices.Clone(c.XS)}
		repairHangul(&g, frames{value: c.TopV, class: c.TopI, k: 4}, rec.chars)
		if !slices.Equal(g.chars, c.Out) || !slices.Equal(g.confs, c.OutCS) || !slices.Equal(g.xs, c.OutXS) || !slices.Equal(g.frames, c.OutFR) {
			t.Errorf("hangul %d: %+q %v from %+q, want %+q %v", i, g.chars, g.frames, c.Seq, c.Out, c.OutFR)
		}
	}
	for _, c := range ref.Lines {
		if got := fixScripts(c.In); got != c.Out {
			t.Errorf("fixScripts(%+q) = %+q, want %+q", c.In, got, c.Out)
		}
	}
	for _, c := range ref.Pages {
		got := slices.Clone(c.In)
		fixCedillas(got)
		if !slices.Equal(got, c.Out) {
			t.Errorf("fixCedillas(%+q) = %+q, want %+q", c.In, got, c.Out)
		}
	}
}
