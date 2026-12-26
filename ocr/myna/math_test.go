package myna

import (
	"image"
	"math"
	"os"
	"slices"
	"testing"
)

func TestFormulasMatchMyna(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to run")
	}
	e, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	var ref []struct {
		Page  string
		Boxes [][6]float64
		Reads []struct {
			Crop  [4]int
			Latex string
			Conf  float64
		}
		HTML string
	}
	load(t, "testdata/math_pages.json", &ref)
	for _, p := range ref {
		g := readGray(t, "../../"+p.Page)
		boxes, err := e.math.detect(g, mathThreshold, inlineThreshold)
		if err != nil {
			t.Fatal(err)
		}
		if len(boxes) != len(p.Boxes) {
			t.Errorf("%s: %d formula boxes, want %d", p.Page, len(boxes), len(p.Boxes))
		}
		for _, w := range p.Boxes {
			found := false
			for _, b := range boxes {
				if b.class == int(w[5]) && math.Abs(b.x0-w[0]) < 0.5 && math.Abs(b.y0-w[1]) < 0.5 &&
					math.Abs(b.x1-w[2]) < 0.5 && math.Abs(b.y1-w[3]) < 0.5 {
					found = true
				}
			}
			if !found {
				t.Errorf("%s: no box at %v", p.Page, w)
			}
		}
		for _, r := range p.Reads {
			latex, conf, err := e.math.read(g.SubImage(image.Rect(r.Crop[0], r.Crop[1], r.Crop[2], r.Crop[3])).(*image.Gray))
			if err != nil {
				t.Fatal(err)
			}
			if latex != r.Latex || math.Abs(conf-r.Conf) > 0.01 {
				t.Errorf("%s: read %q (%.3f), want %q (%.3f)", p.Page, latex, conf, r.Latex, r.Conf)
			}
		}
		got, err := e.read(g)
		if err != nil {
			t.Fatal(err)
		}
		if h := got.html(); h != p.HTML {
			t.Errorf("%s: HTML differs:\n%s\nwant:\n%s", p.Page, h, p.HTML)
		}
	}
}

// The expected values are myna-ocr's math_content, _inline_plain and
// _cjk_share on the same strings.
func TestFormulaGuards(t *testing.T) {
	for latex, want := range map[string]bool{
		`\mathrm{Annual}\mathrm{Report}`: false, `x^{2}`: true, `\frac{a}{b}`: true, `ab`: false, `a b`: true,
		`\text{the harbour}=x`: false, `E=mc`: true,
	} {
		if got := mathContent(latex); got != want {
			t.Errorf("mathContent(%q) = %v", latex, got)
		}
	}
	for latex, want := range map[string]bool{`\mathrm{the}`: true, `1897`: true, `(a)`: true, `a)`: true, `x_{1}`: false, `3.14`: true} {
		if got := inlinePlain(latex); got != want {
			t.Errorf("inlinePlain(%q) = %v", latex, got)
		}
	}
}

// Lines laid by hand reach what the test pages do not: a box of several rows,
// and lines the detector left that still read as formulas.
func TestDisplayFormulasMatchMyna(t *testing.T) {
	var ref struct {
		Lines  [][2]any
		Pieces []struct {
			Box    [4]int
			Lines  [][4]float64
			Pieces [][4]int
		}
		Out [][3]any
	}
	load(t, "testdata/display.json", &ref)
	g := readGray(t, "testdata/formulas.png")
	for _, p := range ref.Pieces {
		box := part(g, float64(p.Box[0]), float64(p.Box[1]), float64(p.Box[2]), float64(p.Box[3]))
		b, w, h := pixels(box)
		if got := mathPieces(inkOf(b, w, h), p.Lines); !slices.Equal(got, p.Pieces) {
			t.Errorf("pieces of %v: %v, want %v", p.Box, got, p.Pieces)
		}
	}
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		return
	}
	e, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	var segs []segment
	for i, l := range ref.Lines {
		var box [4]float32
		for k, v := range l[1].([]any) {
			box[k] = float32(v.(float64))
		}
		s := segment{text: l[0].(string), box: box, size: 30, conf: 0.9, line: i}
		boxWords(&s)
		segs = append(segs, s)
	}
	segs, _, err = e.displayMath(g, segs)
	if err != nil {
		t.Fatal(err)
	}
	if segs, err = e.proposeMath(g, segs); err != nil {
		t.Fatal(err)
	}
	var got, want []string
	for _, s := range segs {
		got = append(got, s.text)
	}
	for _, s := range ref.Out {
		want = append(want, s[0].(string))
	}
	if !slices.Equal(got, want) {
		t.Errorf("lines:\n%q\nwant:\n%q", got, want)
	}
}
