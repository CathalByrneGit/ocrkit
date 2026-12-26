package pleias

import (
	"encoding/json"
	"fmt"
	"math"
	"reflect"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func TestLogHingeJML(t *testing.T) {
	succ := [][]float32{{-9, 5, 0, -9}, {0, -9, 5, -9}, {0, 0, -9, 5}}
	start := []float32{0, 1, -5}
	before := [][]float32{{0, 0, 0}, {-10, 0, 0}, {0, 0, 0}} // 1 must not precede 0
	if got := logHingeJML(succ, start, before, 3); !reflect.DeepEqual(got, []int{0, 1, 2}) {
		t.Errorf("order %v, want [0 1 2]", got)
	}
	if got := logHingeJML([][]float32{{0, 0}}, []float32{0}, [][]float32{{0}}, 1); !reflect.DeepEqual(got, []int{0}) {
		t.Errorf("n=1: %v", got)
	}
}

func fnum(v any) float64 { f, _ := v.(float64); return f }

// fixturePageLines turns the lines reference.py recorded at assemble_page
// into the engine's form.
func fixturePageLines(f engFixture) []pageLine {
	var out []pageLine
	for _, m := range f.Lines {
		var l pageLine
		b := m["bbox"].([]any)
		l.BBox = ocr.Rect{X0: fnum(b[0]), Y0: fnum(b[1]), X1: fnum(b[2]), Y1: fnum(b[3])}
		for k, p := range m["quad"].([]any) {
			pt := p.([]any)
			l.Quad[k] = ocr.Point{X: fnum(pt[0]), Y: fnum(pt[1])}
		}
		l.Text = m["text"].(string)
		l.HW = fnum(m["hw"]) != 0
		l.Conf = fnum(m["rconf"])
		l.PM = fnum(m["pm"])
		l.Maths = fnum(m["r5"]) == 4
		l.Math = m["src"] == "fl"
		l.Cont = m["fl_cont"] == true
		if e, ok := m["rec_emb"].([]any); ok {
			for _, v := range e {
				l.Emb = append(l.Emb, float32(fnum(v)))
			}
		}
		out = append(out, l)
	}
	return out
}

func fixtureRegions(f engFixture) []region {
	var out []region
	for _, m := range f.Regs {
		b := m["bbox"].([]any)
		out = append(out, region{Cls: m["cls"].(string), Score: fnum(m["score"]),
			BBox: ocr.Rect{X0: fnum(b[0]), Y0: fnum(b[1]), X1: fnum(b[2]), Y1: fnum(b[3])}})
	}
	return out
}

// jsonish round-trips v through JSON, so Go maps compare with fixtures.
func jsonish(t *testing.T, v any) any {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	var out any
	if err := json.Unmarshal(b, &out); err != nil {
		t.Fatal(err)
	}
	return out
}

// sameDoc compares element JSON: coordinates within tol, all else exact.
func sameDoc(path string, got, want any, tol float64, coord bool) []string {
	switch w := want.(type) {
	case map[string]any:
		g, ok := got.(map[string]any)
		if !ok {
			return []string{fmt.Sprintf("%s: got %T, want object", path, got)}
		}
		var errs []string
		for k := range w {
			if _, ok := g[k]; !ok {
				errs = append(errs, fmt.Sprintf("%s.%s: missing", path, k))
			}
		}
		for k := range g {
			if _, ok := w[k]; !ok {
				errs = append(errs, fmt.Sprintf("%s.%s: unexpected", path, k))
			}
		}
		for k, wv := range w {
			if gv, ok := g[k]; ok {
				errs = append(errs, sameDoc(path+"."+k, gv, wv, tol, coord || k == "bbox" || k == "quad" || k == "value_bbox")...)
			}
		}
		return errs
	case []any:
		g, ok := got.([]any)
		if !ok || len(g) != len(w) {
			return []string{fmt.Sprintf("%s: got %v, want %v", path, got, want)}
		}
		var errs []string
		for i := range w {
			errs = append(errs, sameDoc(fmt.Sprintf("%s[%d]", path, i), g[i], w[i], tol, coord)...)
		}
		return errs
	case float64:
		g, ok := got.(float64)
		if !ok || (coord && math.Abs(g-w) > tol) || (!coord && g != w) {
			return []string{fmt.Sprintf("%s: got %v, want %v", path, got, want)}
		}
		return nil
	default:
		if !reflect.DeepEqual(got, want) {
			return []string{fmt.Sprintf("%s: got %q, want %q", path, got, want)}
		}
		return nil
	}
}

func TestAssembleFixtures(t *testing.T) {
	e := testEngine(t)
	m, err := e.b.rel2()
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range engineFixtures {
		if isStripFx(name) { // the strip path makes its own one-element doc
			continue
		}
		t.Run(name, func(t *testing.T) {
			g, f := loadEngineFixture(t, name)
			g = upright(t, g, f)
			els, lines, err := m.assemble(g, fixturePageLines(f), fixtureRegions(f), assembleOpts{})
			if err != nil {
				t.Fatal(err)
			}
			js := elementsJSON(els, lines, g.W, g.H)
			unrotate(js, f.Orient.RotK)
			errs := sameDoc("elements", jsonish(t, js), jsonish(t, f.Doc.Elements), 1, false)
			for i, s := range errs {
				if i == 15 {
					t.Errorf("... %d more", len(errs)-15)
					break
				}
				t.Error(s)
			}
		})
	}
}
