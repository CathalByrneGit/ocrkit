package pleias

import (
	"encoding/json"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

var fixtureNames = []string{"borderless", "multiline", "spanning", "two"}

type fixtureTable struct {
	Idx    []int          `json:"idx"`
	RowG   map[string]int `json:"rowg"`
	ColG   map[string]int `json:"colg"`
	CSpan  map[string]int `json:"cspan"`
	RSpan  map[string]int `json:"rspan"`
	Result struct {
		NRows      int  `json:"n_rows"`
		NCols      int  `json:"n_cols"`
		HeaderRows int  `json:"header_rows"`
		GridOK     bool `json:"grid_ok"`
		Cells      []struct {
			Row      int         `json:"row"`
			Col      int         `json:"col"`
			RowSpan  int         `json:"row_span"`
			ColSpan  int         `json:"col_span"`
			Text     string      `json:"text"`
			Lines    []int       `json:"lines"`
			BBox     *[4]float64 `json:"bbox_px"`
			IsHeader bool        `json:"is_header"`
			Empty    bool        `json:"empty"`
		} `json:"cells"`
	} `json:"result"`
}

type fixture struct {
	Width  int `json:"width"`
	Height int `json:"height"`
	Lines  []struct {
		BBox [4]float64 `json:"bbox"`
		Text string     `json:"text"`
	} `json:"lines"`
	Order  []int                      `json:"order"`
	Feats  [][]float64                `json:"feats"`
	Bags   [][]int                    `json:"bags"`
	GE     [][]float64                `json:"ge"`
	Out    map[string]json.RawMessage `json:"out"`
	Cls    []int                      `json:"cls"`
	Grp    []int                      `json:"grp"`
	CellG  []int                      `json:"cellg"`
	Tables []fixtureTable             `json:"tables"`

	img image.Image
}

func loadFixture(t *testing.T, name string) *fixture {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", name+".json"))
	if err != nil {
		t.Fatal(err)
	}
	fx := &fixture{}
	if err := json.Unmarshal(b, fx); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join("testdata", name+".png"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if fx.img, _, err = image.Decode(f); err != nil {
		t.Fatal(err)
	}
	return fx
}

// ocrLines returns the fixture's lines as ocrkit lines, in ocrkit's order.
func (fx *fixture) ocrLines() []ocr.Line {
	out := make([]ocr.Line, len(fx.Lines))
	for i, l := range fx.Lines {
		out[i] = ocr.Line{Text: l.Text, BBox: ocr.Rect{X0: l.BBox[0], Y0: l.BBox[1], X1: l.BBox[2], Y1: l.BBox[3]}}
	}
	return out
}

// mat reads a 2-D output of rel2 recorded by the reference script.
func (fx *fixture) mat(t *testing.T, name string) [][]float32 {
	t.Helper()
	var m [][]float32
	if err := json.Unmarshal(fx.Out[name], &m); err != nil {
		t.Fatalf("out %s: %v", name, err)
	}
	return m
}

// modelDir returns the installed Pleias-OCR onnx directory, or skips.
func modelDir(t *testing.T) string {
	t.Helper()
	root := os.Getenv("OCRKIT_MODELS")
	if root == "" {
		t.Skip("OCRKIT_MODELS not set")
	}
	d := filepath.Join(root, "hub", "PleIAs", "Pleias-OCR", "onnx")
	if _, err := os.Stat(filepath.Join(d, "rel2.onnx")); err != nil {
		t.Skip("rel2 not installed under OCRKIT_MODELS")
	}
	return d
}
