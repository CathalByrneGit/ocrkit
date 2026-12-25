package myna

import (
	"crypto/sha256"
	"encoding/hex"
	"os"
	"testing"
)

func TestScansAreTurnedUpright(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	var ref []struct {
		Page      string
		Angle     float64
		Turns     int
		Deskewed  string
		Read, Net [2]float64
		HTML      string
		Boxes     [][4]float32
	}
	load(t, "testdata/upright_pages.json", &ref)
	var e *Engine
	if dir != "" {
		var err error
		if e, err = Open(dir); err != nil {
			t.Fatal(err)
		}
	}
	for _, p := range ref {
		g := readGray(t, "../../"+p.Page)
		d, a := deskew(g)
		if a-p.Angle > 0.001 || p.Angle-a > 0.001 {
			t.Errorf("%s: angle %g, want %g", p.Page, a, p.Angle)
		}
		if sum := sha256.Sum256(d.Pix); hex.EncodeToString(sum[:]) != p.Deskewed {
			t.Errorf("%s: straightened pixels differ", p.Page)
		}
		if e == nil {
			continue
		}
		k, err := e.orient(d)
		if err != nil {
			t.Fatal(err)
		}
		if k != p.Turns {
			t.Errorf("%s: %d turns, want %d", p.Page, k, p.Turns)
		}
		got, err := e.read(g)
		if err != nil {
			t.Fatal(err)
		}
		if h := got.html(); h != p.HTML {
			t.Errorf("%s: HTML differs:\n%s\nwant:\n%s", p.Page, h, p.HTML)
			continue
		}
		for i, b := range got.blocks {
			if d := worst(b.box[:], p.Boxes[i][:]); d > 1 {
				t.Errorf("%s: block %d at %v, want %v", p.Page, i, b.box, p.Boxes[i])
				break
			}
		}
	}
}
