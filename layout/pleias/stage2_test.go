package pleias

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"strings"
	"testing"
)

func TestSpliceProse(t *testing.T) {
	b, err := os.ReadFile("testdata/engine/splice.json")
	if err != nil {
		t.Fatal(err)
	}
	var cs []struct{ Reading, Draft, Out string }
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	for _, c := range cs {
		if got := spliceProse(c.Reading, c.Draft); got != c.Out {
			t.Errorf("spliceProse(%q, %q) = %q, want %q", c.Reading, c.Draft, got, c.Out)
		}
	}
}

// The maths pass turns the lines Python gave it into Python's lines.
func TestApplyMathFixture(t *testing.T) {
	e := newTestEngine(t)
	g, _ := loadEngineFixture(t, "maths")
	var f struct {
		In  []map[string]any `json:"math_in"`
		Out []map[string]any `json:"math_out"`
		N   int              `json:"math_n"`
	}
	raw, err := os.ReadFile("testdata/engine/maths.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(raw, &f); err != nil {
		t.Fatal(err)
	}
	lines := fixturePageLines(engFixture{Lines: f.In})
	n, err := e.applyMath(g, lines)
	if err != nil {
		t.Fatal(err)
	}
	if n != f.N {
		t.Errorf("%d maths lines, want %d", n, f.N)
	}
	for i, l := range lines {
		if want := f.Out[i]["text"].(string); l.Text != want {
			t.Errorf("line %d: %q, want %q", i, l.Text, want)
		}
	}
}

func TestLineNetPageFixture(t *testing.T) {
	e := newTestEngine(t)
	for _, name := range []string{"handpage", "handcolumns"} {
		var f struct {
			LineNet struct {
				Boxes [][4]float64
				Crops []struct{ I, W, Sum int }
			}
		}
		raw, err := os.ReadFile("testdata/engine/" + name + ".json")
		if err != nil {
			t.Fatal(err)
		}
		if err := json.Unmarshal(raw, &f); err != nil {
			t.Fatal(err)
		}
		boxes, crops, err := e.linePage(handFixtureGray(t, name))
		if err != nil {
			t.Fatal(err)
		}
		if len(boxes) != len(f.LineNet.Boxes) {
			t.Fatalf("%s: %d boxes, want %d", name, len(boxes), len(f.LineNet.Boxes))
		}
		for i, b := range boxes {
			w := f.LineNet.Boxes[i]
			if math.Abs(b.X0-w[0])+math.Abs(b.Y0-w[1])+math.Abs(b.X1-w[2])+math.Abs(b.Y1-w[3]) > 0.01 {
				t.Errorf("%s box %d: %v, want %v", name, i, b, w)
			}
		}
		for _, c := range f.LineNet.Crops {
			got := crops[c.I]
			if got == nil {
				t.Errorf("%s: no crop %d", name, c.I)
				continue
			}
			sum := 0
			for _, v := range got.Pix {
				sum += int(v)
			}
			if got.W != c.W || sum != c.Sum {
				t.Errorf("%s crop %d: width %d sum %d, want %d %d", name, c.I, got.W, sum, c.W, c.Sum)
			}
		}
	}
}

// handFixtureGray is the page a handwriting fixture was made from.
func handFixtureGray(t *testing.T, name string) *gray {
	t.Helper()
	switch name {
	case "handcolumns":
		g, _ := loadEngineFixture(t, "small")
		return g
	case "handstrip":
		return pngGray(t, "testdata/readers/hw.png")
	}
	return pngGray(t, "testdata/readers/invoice.png")
}

func TestReadHandwrittenFixtures(t *testing.T) {
	e := newTestEngine(t)
	for _, name := range []string{"handstrip", "handpage", "handcolumns"} {
		t.Run(name, func(t *testing.T) {
			f := readFixtureJSON(t, name)
			res, err := e.ReadHandwritten(handFixtureGray(t, name).image())
			if err != nil {
				t.Fatal(err)
			}
			for i, s := range sameDoc("elements", jsonish(t, res.Elements), jsonish(t, f.Doc.Elements), 1, false) {
				if i < 10 {
					t.Error(s)
				}
			}
			if res.Markdown != f.Markdown {
				t.Errorf("markdown:\ngot  %q\nwant %q", res.Markdown, f.Markdown)
			}
		})
	}
}

func pngGray(t *testing.T, path string) *gray {
	t.Helper()
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return toGray(Gray(img))
}

// PrintedOnly leaves maths and handwriting alone even when their models are
// there, as the printed formula pins neither.
func TestPrintedOnly(t *testing.T) {
	e := newTestEngine(t)
	e.PrintedOnly = true
	g, _ := loadEngineFixture(t, "maths")
	res, err := e.Read(g.image())
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(res.Markdown, `\hbar`) {
		t.Error("the maths reader ran")
	}
}

// With Pleias-OCR-Extended's bundle, handwriting in other scripts goes to
// that script's reader.
func TestExtendedHandwrittenFixtures(t *testing.T) {
	dir := os.Getenv("OCRKIT_PLEIAS_EXTENDED_BUNDLE")
	if dir == "" {
		t.Skip("OCRKIT_PLEIAS_EXTENDED_BUNDLE is not set")
	}
	b, err := OpenBundle(dir)
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(b)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"korean", "arabic"} {
		t.Run(name, func(t *testing.T) {
			f := readFixtureJSON(t, "extended_"+name)
			g, _ := loadEngineFixture(t, name)
			res, err := e.ReadHandwritten(g.image())
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Elements) != len(f.Doc.Elements) {
				t.Fatalf("%d elements, want %d", len(res.Elements), len(f.Doc.Elements))
			}
			// goonnx and onnxruntime agree to about 2e-5, so a character two
			// classes all but tie for can differ; the Arabic page has one.
			got, want := []rune(res.Markdown), []rune(f.Markdown)
			allow := map[string]float64{"korean": 0, "arabic": 1}[name]
			if d := editDistance(got, want) * float64(max(len(got), len(want))); d > allow+0.5 {
				t.Errorf("%.0f characters differ:\ngot  %q\nwant %q", d, res.Markdown, f.Markdown)
			}
		})
	}
}
