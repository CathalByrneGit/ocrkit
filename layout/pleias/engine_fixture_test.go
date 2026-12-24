package pleias

import (
	"encoding/json"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"testing"
)

// The engine fixtures, made by testdata/engine/reference.py with
// Pleias-OCR's own Python.
var engineFixtures = []string{"dutch", "korean", "arabic", "natural", "gazetteer", "small", "rotated", "strip", "dense", "blankstrip", "maths"}

// densePage is reference.py's dense_page: the small page tiled 3 rows by 4
// columns, a 2 px black rule down each seam between columns.
func densePage(s *gray) *gray {
	g := newGray(s.W*4, s.H*3)
	for y := 0; y < g.H; y++ {
		for x := 0; x < g.W; x++ {
			g.Pix[y*g.W+x] = s.Pix[(y%s.H)*s.W+x%s.W]
		}
		for c := 1; c < 4; c++ {
			g.Pix[y*g.W+c*s.W-1], g.Pix[y*g.W+c*s.W] = 0, 0
		}
	}
	return g
}

type fxReads struct {
	I    int       `json:"i"`
	Text string    `json:"text"`
	HW   int       `json:"hw"`
	Conf float64   `json:"conf"`
	Emb8 []float64 `json:"emb8"`
}

type engFixture struct {
	Gray   string `json:"gray"`
	Orient *struct {
		PageK     int     `json:"page_k"`
		PageP     float64 `json:"page_p"`
		Lines     int     `json:"lines"`
		P180Mean  float64 `json:"p180_mean"`
		P180Share float64 `json:"p180_share"`
		Flip      bool    `json:"flip"`
		RotK      int     `json:"rot_k"`
	} `json:"orient"`
	Det *struct {
		Boxes [][4]float64     `json:"boxes"`
		Quads [][][2]float64   `json:"quads"`
		Regs  []map[string]any `json:"regs"`
	} `json:"det"`
	RouteIn [][4]float64 `json:"route_in"`
	Route   *struct {
		PScript4 [][4]float64 `json:"p_script4"`
		PMath    []float64    `json:"p_math"`
		PHand    []float64    `json:"p_hand"`
		DocHM    [2]float64   `json:"doc_hm"`
		NTMask   []bool       `json:"nt_mask"`
	} `json:"route"`
	ReadIn      [][4]float64     `json:"read_in"`
	Reads       []fxReads        `json:"reads"`
	CropDropped int              `json:"crop_dropped"`
	Lines       []map[string]any `json:"lines"`
	Regs        []map[string]any `json:"regs"`
	Doc         struct {
		Page     map[string]any   `json:"page"`
		Elements []map[string]any `json:"elements"`
	} `json:"doc"`
	Markdown string `json:"markdown"`
}

func readFixtureJSON(t *testing.T, name string) engFixture {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "engine", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	var f engFixture
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	return f
}

// loadEngineFixture returns a engFixture's page as the engine receives it, and its
// record. "rotated" is dutch.png turned 90° clockwise, as reference.py
// made it.
func loadEngineFixture(t *testing.T, name string) (*gray, engFixture) {
	t.Helper()
	file := name
	switch name {
	case "rotated":
		file = "dutch"
	case "dense":
		file = "small"
	case "blankstrip":
		g := newGray(800, 200)
		for i := range g.Pix {
			g.Pix[i] = 255
		}
		return g, readFixtureJSON(t, name)
	}
	f, err := os.Open(filepath.Join("testdata", "engine", file+".png"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	g := toGray(Gray(img))
	switch name {
	case "rotated":
		g = rot90(g, 3)
	case "dense":
		g = densePage(g)
	}
	return g, readFixtureJSON(t, name)
}

// bundleDir returns the Pleias-OCR bundle named by OCRKIT_PLEIAS_BUNDLE, or
// skips the test.
func bundleDir(t *testing.T) string {
	t.Helper()
	d := os.Getenv("OCRKIT_PLEIAS_BUNDLE")
	if d == "" {
		t.Skip("OCRKIT_PLEIAS_BUNDLE is not set")
	}
	return d
}

// isStripFx reports whether a fixture goes through the single-line strip
// path.
func isStripFx(name string) bool { return name == "strip" || name == "blankstrip" }
