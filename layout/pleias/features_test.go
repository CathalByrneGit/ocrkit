package pleias

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func npyBytes(descr string, fortran bool, shape string, data any) []byte {
	h := fmt.Sprintf("{'descr': '%s', 'fortran_order': %s, 'shape': %s, }", descr, map[bool]string{true: "True", false: "False"}[fortran], shape)
	for (10+len(h)+1)%64 != 0 {
		h += " "
	}
	h += "\n"
	var b bytes.Buffer
	b.WriteString("\x93NUMPY\x01\x00")
	binary.Write(&b, binary.LittleEndian, uint16(len(h)))
	b.WriteString(h)
	order := binary.ByteOrder(binary.LittleEndian)
	if descr[0] == '>' {
		order = binary.BigEndian
	}
	binary.Write(&b, order, data)
	return b.Bytes()
}

func TestReadNpy(t *testing.T) {
	d, shape, err := ReadNpy(bytes.NewReader(npyBytes("<f4", false, "(2, 3)", []float32{1, 2, 3, 4, 5, 6})))
	if err != nil || !reflect.DeepEqual(shape, []int{2, 3}) || !reflect.DeepEqual(d, []float32{1, 2, 3, 4, 5, 6}) {
		t.Fatalf("f4: %v %v %v", d, shape, err)
	}
	d, shape, err = ReadNpy(bytes.NewReader(npyBytes("<f8", false, "(2,)", []float64{0.5, -1})))
	if err != nil || !reflect.DeepEqual(shape, []int{2}) || !reflect.DeepEqual(d, []float32{0.5, -1}) {
		t.Fatalf("f8: %v %v %v", d, shape, err)
	}
	if _, _, err = ReadNpy(bytes.NewReader(npyBytes(">f4", false, "(1,)", []float32{1}))); err == nil {
		t.Fatal("big-endian accepted")
	}
	if _, _, err = ReadNpy(bytes.NewReader(npyBytes("<f4", true, "(1, 1)", []float32{1}))); err == nil {
		t.Fatal("Fortran order accepted")
	}
}

func TestPrepareOrder(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		got := make([]int, len(ls))
		for i, l := range ls {
			got[i] = l.Src
		}
		if !reflect.DeepEqual(got, fx.Order) {
			t.Errorf("%s: order %v, want %v", name, got, fx.Order)
		}
	}
}

func TestPrepareCapsLines(t *testing.T) {
	lines := make([]ocr.Line, 2100)
	for i := range lines {
		y := float64(i * 10)
		lines[i] = ocr.Line{Text: "x", BBox: ocr.Rect{X0: 0, Y0: y, X1: 50, Y1: y + 8}}
	}
	if n := len(prepare(lines)); n != MaxLines {
		t.Fatalf("got %d lines, want %d", n, MaxLines)
	}
}

// checkCols compares feature columns [lo,hi) with the fixture.
func checkCols(t *testing.T, name string, fx *fixture, got [][]float32, lo, hi int, tol float64) {
	t.Helper()
	for i := range fx.Feats {
		for c := lo; c < hi; c++ {
			if d := math.Abs(float64(got[i][c-lo]) - fx.Feats[i][c]); d > tol {
				t.Errorf("%s line %d (%q) feature %d: got %.6f want %.6f", name, i, fx.Lines[fx.Order[i]].Text, c, got[i][c-lo], fx.Feats[i][c])
			}
		}
	}
}

func TestBaseFeats(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		f, bags := baseFeats(ls, fx.Width, fx.Height)
		checkCols(t, name, fx, f, 0, 18, 1e-4)
		if !reflect.DeepEqual(bags, fx.Bags) {
			t.Errorf("%s: bags differ", name)
		}
	}
}

func TestBagsShortText(t *testing.T) {
	// "^a$" is 3 runes: one trigram. "" gives "^$": one slice, the whole string.
	_, bags := baseFeats([]pline{{BBox: ocr.Rect{X1: 10, Y1: 10}, Text: ""}}, 100, 100)
	if len(bags[0]) != 1 {
		t.Fatalf("empty text bags %v", bags[0])
	}
}

func TestRuleFeats(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		hr, vr, w, h := ruleMaps(Gray(fx.img))
		checkCols(t, name, fx, ruleFeats(ls, hr, vr, w, h), 18, 26, 1e-3)
	}
}

func TestVisFeats(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		checkCols(t, name, fx, visFeats(Gray(fx.img), ls), 26, 34, 1e-3)
	}
}

func TestGlyphEmb(t *testing.T) {
	dir := modelDir(t)
	f, err := os.Open(filepath.Join(dir, "rel2_gemb.npy"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gemb, shape, err := ReadNpy(f)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ge := glyphEmb(gemb, shape[1], fx.Bags)
		for i := range ge {
			for k := range ge[i] {
				if d := math.Abs(float64(ge[i][k]) - fx.GE[i][k]); d > 1e-5 {
					t.Fatalf("%s line %d dim %d: got %v want %v", name, i, k, ge[i][k], fx.GE[i][k])
				}
			}
		}
	}
}

func TestFeaturesDegenerateLines(t *testing.T) {
	fx := loadFixture(t, "two")
	g := Gray(fx.img)
	W := float64(fx.Width)
	ls := []pline{
		{BBox: ocr.Rect{X0: 10, Y0: 10, X1: 60, Y1: 30}, Text: ""},
		{BBox: ocr.Rect{X0: 10, Y0: 40, X1: 12, Y1: 42}, Text: "x"},
		{BBox: ocr.Rect{X0: W - 20, Y0: 50, X1: W + 30, Y1: 70}, Text: "edge"},
		{BBox: ocr.Rect{X0: 0, Y0: 80, X1: 4000, Y1: 100}, Text: "very wide"},
	}
	f, _ := features(g, ls)
	for i, row := range f {
		if len(row) != 34 {
			t.Fatalf("line %d: %d features", i, len(row))
		}
		for c, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				t.Errorf("line %d feature %d = %v", i, c, v)
			}
		}
	}
	for _, i := range []int{1, 3} {
		for c := 26; c < 34; c++ {
			if f[i][c] != 0 {
				t.Errorf("line %d vis feature %d = %v, want 0", i, c, f[i][c])
			}
		}
	}
}
