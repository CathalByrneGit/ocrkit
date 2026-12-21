package pleias

import (
	"math"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func rects(bs [][4]float64) []ocr.Rect {
	out := make([]ocr.Rect, len(bs))
	for i, b := range bs {
		out[i] = ocr.Rect{X0: b[0], Y0: b[1], X1: b[2], Y1: b[3]}
	}
	return out
}

func TestRouteFixtures(t *testing.T) {
	e := testEngine(t)
	for _, name := range engineFixtures {
		t.Run(name, func(t *testing.T) {
			g, f := loadEngineFixture(t, name)
			rt, err := e.route(upright(t, g, f), rects(f.RouteIn), false)
			if err != nil {
				t.Fatal(err)
			}
			w := f.Route
			if len(rt.Script) != len(w.PScript4) {
				t.Fatalf("%d rows, want %d", len(rt.Script), len(w.PScript4))
			}
			bad := 0
			for i := range rt.Script {
				am, wam := 0, 0
				for k := 0; k < 4; k++ {
					if !near(float64(rt.Script[i][k]), w.PScript4[i][k], 2e-3) {
						bad++
					}
					if rt.Script[i][k] > rt.Script[i][am] {
						am = k
					}
					if w.PScript4[i][k] > w.PScript4[i][wam] {
						wam = k
					}
				}
				if am != wam {
					t.Errorf("line %d script %d, want %d", i, am, wam)
				}
				if !near(float64(rt.Math[i]), w.PMath[i], 2e-3) || !near(float64(rt.Hand[i]), w.PHand[i], 2e-3) {
					bad++
				}
				if rt.NonText[i] != w.NTMask[i] {
					t.Errorf("line %d non-text %v, want %v", i, rt.NonText[i], w.NTMask[i])
				}
			}
			if bad > 0 {
				t.Errorf("%d probabilities off by more than 2e-3", bad)
			}
			for k := 0; k < 2; k++ {
				if math.Abs(float64(rt.DocHM[k])-w.DocHM[k]) > 2e-3 {
					t.Errorf("doc_hm %v, want %v", rt.DocHM, w.DocHM)
				}
			}
		})
	}
}

func TestTightenStripBox(t *testing.T) {
	g := newGray(200, 60)
	for i := range g.Pix {
		g.Pix[i] = 255
	}
	for y := 20; y < 40; y++ {
		for x := 40; x < 160; x++ {
			g.Pix[y*200+x] = 0
		}
	}
	got := tightenStripBox(g, ocr.Rect{X1: 200, Y1: 60})
	p := math.Max(2, 0.08*20)
	want := ocr.Rect{X0: 40 - p, Y0: 20 - p, X1: 160 + p, Y1: 40 + p}
	if got != want {
		t.Errorf("got %v, want %v", got, want)
	}
}
