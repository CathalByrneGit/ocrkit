package myna

import (
	"math"
	"os"
	"slices"
	"testing"
)

type refWords [][]any

func (w refWords) words() (out []word) {
	for _, v := range w {
		f := func(i int) float32 { return float32(v[i].(float64)) }
		out = append(out, word{[4]float32{f(0), f(1), f(2), f(3)}, v[4].(string)})
	}
	return out
}

type refPage struct {
	Page          string
	Width, Height int
	ZH            bool
	Segs          []struct {
		Text   string
		Box    [4]float32
		Size   float64
		Line   int
		Words  refWords
		Spaced refWords
	}
	HR, VR [][4]float32
	Blocks []struct {
		Label string
		Segs  []int
	}
	Feats []float32
	IDs   []int64
	NB    []int64
	NBM   []int64
	EF    []float32
}

func (p refPage) segments() (out []segment) {
	for _, s := range p.Segs {
		out = append(out, segment{text: s.Text, box: s.Box, size: s.Size, line: s.Line, words: s.Words.words(), spaced: s.Spaced.words()})
	}
	return out
}

func worst(a, b []float32) (w float64) {
	if len(a) != len(b) {
		return math.Inf(1)
	}
	for i := range a {
		w = max(w, math.Abs(float64(a[i]-b[i])))
	}
	return w
}

func TestLayoutMatchesMyna(t *testing.T) {
	var ref []refPage
	load(t, "testdata/layout_pages.json", &ref)
	var model *wordGraph
	if dir := os.Getenv("OCRKIT_MYNA_MODELS"); dir != "" {
		m, err := openWordGraph(dir)
		if err != nil {
			t.Fatal(err)
		}
		model = m
	}
	for _, p := range ref {
		path := p.Page
		if path[0] != '/' {
			path = "../../" + path
		}
		g := readGray(t, path)
		segs := p.segments()
		hr, vr := findRules(g, medianHeight(segs), boxesOfSegments(segs))
		key := func(r [][4]float32) []string {
			var out []string
			for _, b := range r {
				out = append(out, sprintBox(b))
			}
			slices.Sort(out)
			return out
		}
		if !slices.Equal(key(hr), key(p.HR)) || !slices.Equal(key(vr), key(p.VR)) {
			t.Errorf("%s: rules differ: %d and %d, want %d and %d", p.Page, len(hr), len(vr), len(p.HR), len(p.VR))
		}
		if p.Feats != nil {
			words := modelWords(segs)
			in := prepare(words, float32(p.Width), float32(p.Height), &ruling{p.HR, p.VR})
			if d := worst(in.feats, p.Feats); d > 1e-5 {
				t.Errorf("%s: features differ by %g", p.Page, d)
			}
			if !slices.Equal(in.ids, p.IDs) || !slices.Equal(in.nb, p.NB) || !slices.Equal(in.nbm, p.NBM) {
				t.Errorf("%s: neighbourhood differs", p.Page)
			}
			if d := worst(in.edges, p.EF); d > 1e-5 {
				t.Errorf("%s: edge features differ by %g", p.Page, d)
			}
		}
		if model == nil {
			continue
		}
		task := taskPage
		if p.ZH {
			task = taskCJK
		}
		got, err := model.blocks(segs, p.Width, p.Height, &ruling{p.HR, p.VR}, task)
		if err != nil {
			t.Fatal(err)
		}
		same := 0
		for _, want := range p.Blocks {
			if slices.ContainsFunc(got, func(b block) bool { return b.label == want.Label && slices.Equal(b.segs, want.Segs) }) {
				same++
			}
		}
		if same != len(p.Blocks) || len(got) != len(p.Blocks) {
			t.Errorf("%s: %d of %d blocks the same (%d found)", p.Page, same, len(p.Blocks), len(got))
		}
	}
}
