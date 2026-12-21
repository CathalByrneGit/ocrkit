package pleias

import (
	"math"
	"testing"
)

// testEngine opens the bundle named by OCRKIT_PLEIAS_BUNDLE, or skips.
func testEngine(t *testing.T) *Engine {
	t.Helper()
	b, err := OpenBundle(bundleDir(t))
	if err != nil {
		t.Fatal(err)
	}
	return &Engine{b: b, cfg: b.Cfg}
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

// upright is the page detectPage saw: normalised, then turned as the
// Python turned it.
func upright(t *testing.T, g *gray, f engFixture) *gray {
	g = normalizeDarkMicrofilm(g)
	if f.Orient != nil && f.Orient.RotK != 0 {
		g = rot90(g, f.Orient.RotK)
	}
	return g
}

func TestDetectPageFixtures(t *testing.T) {
	e := testEngine(t)
	for _, name := range engineFixtures {
		if name == "strip" {
			continue
		}
		t.Run(name, func(t *testing.T) {
			g, f := loadEngineFixture(t, name)
			boxes, quads, regs, err := e.detectPage(upright(t, g, f), nil)
			if err != nil {
				t.Fatal(err)
			}
			want := f.Det.Boxes
			if len(boxes) != len(want) {
				t.Fatalf("%d boxes, want %d", len(boxes), len(want))
			}
			for i, b := range boxes {
				w := want[i]
				if !near(b.X0, w[0], 1) || !near(b.Y0, w[1], 1) || !near(b.X1, w[2], 1) || !near(b.Y1, w[3], 1) {
					t.Errorf("box %d = %v, want %v", i, b, w)
					continue
				}
				q, ok := quads[boxKey(b)]
				if wq := f.Det.Quads[i]; wq != nil {
					if !ok {
						t.Errorf("box %d has no quad", i)
						continue
					}
					for k := 0; k < 4; k++ {
						if !near(q[k].X, wq[k][0], 1) || !near(q[k].Y, wq[k][1], 1) {
							t.Errorf("quad %d = %v, want %v", i, q, wq)
							break
						}
					}
				}
			}
			if len(regs) != len(f.Det.Regs) {
				t.Fatalf("%d regions, want %d", len(regs), len(f.Det.Regs))
			}
			for i, r := range regs {
				w := f.Det.Regs[i]
				wb := w["bbox"].([]any)
				if r.Cls != w["cls"] || !near(r.BBox.X0, wb[0].(float64), 1) || !near(r.BBox.Y0, wb[1].(float64), 1) ||
					!near(r.BBox.X1, wb[2].(float64), 1) || !near(r.BBox.Y1, wb[3].(float64), 1) {
					t.Errorf("region %d = %+v, want %v", i, r, w)
				}
			}
		})
	}
}

func TestNormalizeDarkMicrofilm(t *testing.T) {
	g := newGray(10, 10)
	for i := range g.Pix {
		g.Pix[i] = 80
	}
	for i := 0; i < 20; i++ {
		g.Pix[i] = 120
	}
	out := normalizeDarkMicrofilm(g)
	// p50 = 80, p95 = 120: scaled by 242/120
	if out.Pix[50] != 161 || out.Pix[0] != 242 {
		t.Errorf("got %d %d", out.Pix[50], out.Pix[0])
	}
	white := newGray(10, 10)
	for i := range white.Pix {
		white.Pix[i] = 250
	}
	if normalizeDarkMicrofilm(white).Pix[3] != 250 {
		t.Error("white page changed")
	}
}
