package pleias

import (
	"math"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func TestCTCDecode(t *testing.T) {
	chars := []string{"a", "b", "c", "d", "e", "f"}
	// id k is chars[k-2]; 0 is blank, 1 an empty token
	if got := ctcDecode([]int{0, 5, 5, 0, 6, 1, 7}, chars); got != "def" {
		t.Errorf("got %q", got)
	}
	tex := []string{`\alpha`, "x"}
	if got := ctcDecode([]int{2, 3}, tex); got != `\alpha x` {
		t.Errorf("got %q", got)
	}
}

func TestVisualRTL(t *testing.T) {
	if got := visualRTL("abc 12"); got != "abc 12" {
		t.Errorf("got %q", got)
	}
	if got := visualRTL("שלום 12"); got != "12 םולש" {
		t.Errorf("got %q", got)
	}
}

// fixtureReadInputs gives readPage what predict_image gave it.
func fixtureReadInputs(name string, f engFixture) ([]ocr.Rect, map[[4]float64]ocr.Quad, routing) {
	boxes := rects(f.ReadIn)
	quads := map[[4]float64]ocr.Quad{}
	if !isStripFx(name) {
		for i, b := range f.Det.Boxes {
			if q := f.Det.Quads[i]; q != nil {
				var qq ocr.Quad
				for k := 0; k < 4; k++ {
					qq[k] = ocr.Point{X: q[k][0], Y: q[k][1]}
				}
				quads[b] = qq
			}
		}
	}
	var rt routing
	for i := range f.Route.PScript4 {
		if !isStripFx(name) && f.Route.NTMask[i] {
			continue
		}
		var s [4]float32
		for k := range s {
			s[k] = float32(f.Route.PScript4[i][k])
		}
		rt.Script = append(rt.Script, s)
		rt.Math = append(rt.Math, float32(f.Route.PMath[i]))
		rt.Hand = append(rt.Hand, float32(f.Route.PHand[i]))
		rt.NonText = append(rt.NonText, false)
	}
	return boxes, quads, rt
}

func TestReadPageFixtures(t *testing.T) {
	e := testEngine(t)
	for _, name := range engineFixtures {
		t.Run(name, func(t *testing.T) {
			g, f := loadEngineFixture(t, name)
			boxes, quads, rt := fixtureReadInputs(name, f)
			reads, dropped, err := e.readPage(upright(t, g, f), boxes, quads, rt, isStripFx(name), handPage{})
			if err != nil {
				t.Fatal(err)
			}
			if dropped != f.CropDropped || len(reads) != len(f.Reads) {
				t.Fatalf("%d reads (%d dropped), want %d (%d)", len(reads), dropped, len(f.Reads), f.CropDropped)
			}
			for _, w := range f.Reads {
				r, ok := reads[w.I]
				if !ok {
					t.Errorf("line %d not read", w.I)
					continue
				}
				if r.Text != w.Text || r.HW != (w.HW != 0) || !near(r.Conf, w.Conf, 2e-3) {
					t.Errorf("line %d: %q hw %v conf %.4f, want %q hw %v conf %.4f", w.I, r.Text, r.HW, r.Conf, w.Text, w.HW != 0, w.Conf)
				}
				if (r.Emb == nil) != (w.Emb8 == nil) {
					t.Errorf("line %d: embedding present %v, want %v", w.I, r.Emb != nil, w.Emb8 != nil)
					continue
				}
				for k, v := range w.Emb8 {
					if !near(float64(r.Emb[k]), v, 2e-3) {
						t.Errorf("line %d: emb[%d] %.4f, want %.4f", w.I, k, r.Emb[k], v)
						break
					}
				}
			}
		})
	}
}

func TestExp32(t *testing.T) {
	for x := float32(-20); x <= 0; x += 0.001 {
		want := math.Exp(float64(x))
		if got := float64(exp32(x)); math.Abs(got-want) > 2e-7*want {
			t.Fatalf("exp32(%v) = %v, want %v", x, got, want)
		}
	}
}

func BenchmarkCTCGreedyCJK(b *testing.B) {
	const T, C = 200, 14354
	lg := make([]float32, T*C)
	for i := range lg {
		lg[i] = float32((i*7919)%1000)/20 - 45 // mostly far below the max, as real logits are
	}
	chars := make([]string, C)
	for i := range chars {
		chars[i] = "x"
	}
	for b.Loop() {
		ctcGreedy(lg, T, C, chars)
	}
}
