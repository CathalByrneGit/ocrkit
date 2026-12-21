package pleias

import (
	"image"
	"image/color"
	"sync"
	"testing"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

func TestCountTextRows(t *testing.T) {
	r := func(x0, y0, x1, y1 float64) ocr.Rect { return ocr.Rect{X0: x0, Y0: y0, X1: x1, Y1: y1} }
	if n := countTextRows([]ocr.Rect{r(0, 10, 300, 40), r(320, 12, 600, 41)}, 640); n != 1 {
		t.Errorf("one row split in two words: %d rows, want 1", n)
	}
	if n := countTextRows([]ocr.Rect{r(0, 10, 600, 40), r(0, 50, 600, 80)}, 640); n != 2 {
		t.Errorf("two stacked rows: %d, want 2", n)
	}
	if n := countTextRows(nil, 640); n != 0 {
		t.Errorf("no boxes: %d, want 0", n)
	}
}

func newTestEngine(t *testing.T) *Engine {
	t.Helper()
	b, err := OpenBundle(bundleDir(t))
	if err != nil {
		t.Fatal(err)
	}
	e, err := NewEngine(b)
	if err != nil {
		t.Fatal(err)
	}
	return e
}

func checkRead(t *testing.T, e *Engine, name string) *PageResult {
	t.Helper()
	g, f := loadEngineFixture(t, name)
	res, err := e.Read(g.image())
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	errs := sameDoc("elements", jsonish(t, res.Elements), jsonish(t, f.Doc.Elements), 1, false)
	for i, s := range errs {
		if i == 10 {
			t.Errorf("%s: ... %d more", name, len(errs)-10)
			break
		}
		t.Errorf("%s: %s", name, s)
	}
	if res.Markdown != f.Markdown {
		t.Errorf("%s markdown:\ngot  %q\nwant %q", name, res.Markdown, f.Markdown)
	}
	return res
}

func TestReadFixtures(t *testing.T) {
	e := newTestEngine(t)
	for _, name := range engineFixtures {
		t.Run(name, func(t *testing.T) { checkRead(t, e, name) })
	}
}

func TestReadBlank(t *testing.T) {
	e := newTestEngine(t)
	img := image.NewGray(image.Rect(0, 0, 800, 600))
	for i := range img.Pix {
		img.Pix[i] = 255
	}
	res, err := e.Read(img)
	if err != nil {
		t.Fatal(err)
	}
	if len(res.Elements) != 0 || res.Markdown != "\n" || len(res.Page.Blocks) != 0 {
		t.Errorf("blank page: %d elements, %d blocks, markdown %q", len(res.Elements), len(res.Page.Blocks), res.Markdown)
	}
	// a colour image goes through the same grayscale conversion
	rgba := image.NewRGBA(image.Rect(0, 0, 64, 48))
	for i := range rgba.Pix {
		rgba.Pix[i] = 255
	}
	rgba.Set(3, 3, color.RGBA{0, 0, 0, 255})
	if _, err := e.Read(rgba); err != nil {
		t.Fatal(err)
	}
}

func TestReadConcurrent(t *testing.T) {
	e := newTestEngine(t)
	var wg sync.WaitGroup
	for _, name := range []string{"dutch", "korean"} {
		wg.Add(1)
		go func() {
			defer wg.Done()
			checkRead(t, e, name)
		}()
	}
	wg.Wait()
}

func TestPageMapping(t *testing.T) {
	e := newTestEngine(t)
	res := checkRead(t, e, "korean")
	p := res.Page
	var table, heading bool
	for _, b := range p.Blocks {
		if b.Kind == "table" {
			table = true
			if b.Type != doc.Table || len(b.Cells) == 0 || len(b.Rows) == 0 {
				t.Errorf("table block: type %q, %d cells, %d rows", b.Type, len(b.Cells), len(b.Rows))
			}
		}
		if b.Kind == "heading" {
			heading = true
			if b.Type != doc.Heading || b.Level != 2 {
				t.Errorf("heading block: type %q level %d", b.Type, b.Level)
			}
		}
		for _, i := range b.Lines {
			if i < 0 || i >= len(p.Lines) {
				t.Errorf("block %q line %d out of %d", b.Kind, i, len(p.Lines))
			}
		}
		for _, c := range b.Cells {
			for _, i := range c.Lines {
				if i < 0 || i >= len(p.Lines) {
					t.Errorf("cell line %d out of %d", i, len(p.Lines))
				}
			}
		}
	}
	if !table || !heading {
		t.Errorf("korean: table %v, heading %v", table, heading)
	}
	if g, _ := loadEngineFixture(t, "korean"); p.Width != g.W || p.Height != g.H {
		t.Errorf("page %dx%d, image %dx%d", p.Width, p.Height, g.W, g.H)
	}
	// on the rotated page, lines come back in the input's pixels
	g, _ := loadEngineFixture(t, "rotated")
	rr, err := e.Read(g.image())
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range rr.Page.Lines {
		if l.BBox.X1 > float64(g.W)+1 || l.BBox.Y1 > float64(g.H)+1 || l.BBox.Y1-l.BBox.Y0 < l.BBox.X1-l.BBox.X0 && len([]rune(l.Text)) > 20 {
			t.Errorf("rotated line %q has box %v on a %dx%d page", l.Text, l.BBox, g.W, g.H)
			break
		}
	}
}

// TestDenseBranches checks that the dense fixture really takes the rarer
// detection branches it was made for, so its match with Pleias covers them.
func TestDenseBranches(t *testing.T) {
	e := newTestEngine(t)
	g, _ := loadEngineFixture(t, "dense")
	taken := map[string]bool{}
	traceHook = func(b string, ok bool) { taken[b] = taken[b] || ok }
	defer func() { traceHook = nil }()
	if _, err := e.Read(g.image()); err != nil {
		t.Fatal(err)
	}
	for _, b := range []string{"det_dense", "det_dense_colrule", "vote_zoom"} {
		if !taken[b] {
			t.Errorf("dense page did not take %s (%v)", b, taken)
		}
	}
}

func TestReadEmptyImage(t *testing.T) {
	e := newTestEngine(t)
	for _, r := range []image.Rectangle{image.Rect(0, 0, 0, 0), image.Rect(0, 0, 0, 50), image.Rect(0, 0, 50, 0)} {
		res, err := e.Read(image.NewGray(r))
		if err != nil {
			t.Fatalf("%v: %v", r, err)
		}
		if len(res.Elements) != 0 || res.Markdown != "\n" {
			t.Errorf("%v: %d elements, markdown %q", r, len(res.Elements), res.Markdown)
		}
	}
}

func TestNewEngineUnsupportedConfig(t *testing.T) {
	for name, set := range map[string]func(*Config){
		"decoder":      func(c *Config) { c.RelDecoder = "chain_before" },
		"no before":    func(c *Config) { c.RelBefore = false },
		"route window": func(c *Config) { c.RouteWindow = 3 },
		"dark line":    func(c *Config) { c.DarkLine = true },
	} {
		b, err := OpenBundle(bundleDir(t))
		if err != nil {
			t.Fatal(err)
		}
		set(&b.Cfg)
		if _, err := NewEngine(b); err == nil {
			t.Errorf("%s: NewEngine accepted a setting the port does not implement", name)
		}
	}
}

func TestPageRegionsNotBlocks(t *testing.T) {
	e := newTestEngine(t)
	g, f := loadEngineFixture(t, "arabic") // three image regions
	res, err := e.Read(g.image())
	if err != nil {
		t.Fatal(err)
	}
	nText := 0
	for _, el := range f.Doc.Elements {
		if _, ok := el["lines"]; ok || el["type"] == "table" || el["type"] == "field" {
			nText++
		}
	}
	if len(res.Page.Blocks) != nText {
		t.Errorf("%d blocks, want %d (regions left out)", len(res.Page.Blocks), nText)
	}
	for _, b := range res.Page.Blocks {
		if b.Type == doc.Paragraph && b.Text == "" {
			t.Errorf("empty paragraph block, kind %q", b.Kind)
		}
	}
}
