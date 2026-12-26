package myna

import (
	"math"
	"os"
	"testing"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

func TestLinesReadAsMynaReadsThem(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to the Myna model directory")
	}
	var ref []struct {
		Page  string `json:"page"`
		Lines []struct {
			Centre [][2]float32 `json:"centre"`
			H      float64      `json:"h"`
			RH     float64      `json:"rh"`
			RY     float64      `json:"ry"`
			Width  int          `json:"width"`
			Text   string       `json:"text"`
			Conf   float64      `json:"conf"`
			XS     []float64    `json:"xs"`
		} `json:"lines"`
	}
	load(t, "testdata/read_pages.json", &ref)
	ref1, err := openRefiner(dir)
	if err != nil {
		t.Fatal(err)
	}
	rec, err := openReader(dir, "rec_topk", "meta")
	if err != nil {
		t.Fatal(err)
	}
	for _, page := range ref {
		g := readGray(t, "../../layout/pleias/testdata/"+page.Page)
		lines := make([]seen, len(page.Lines))
		for i, l := range page.Lines {
			lines[i] = seen{l.Centre, l.H}
		}
		fitted, err := ref1.refine(g, lines)
		if err != nil {
			t.Fatal(err)
		}
		crops := make([]cv.Plane, len(lines))
		for i, f := range fitted {
			want := page.Lines[i]
			if !near(f.h, want.RH, 0.02) || !near(float64(f.centre[0][1]), want.RY, 0.02) {
				t.Errorf("%s line %d: refined to h=%v y=%v, want %v %v", page.Page, i, f.h, f.centre[0][1], want.RH, want.RY)
			}
			crops[i] = cropLine(g, f.centre, f.h).crop
			if crops[i].W != want.Width {
				t.Errorf("%s line %d: crop width %d, want %d", page.Page, i, crops[i].W, want.Width)
			}
		}
		got, err := rec.read(crops)
		if err != nil {
			t.Fatal(err)
		}
		same := 0
		for i, r := range got {
			want := page.Lines[i]
			if r.text != want.Text {
				t.Logf("%s line %d: %q, want %q", page.Page, i, r.text, want.Text)
				continue
			}
			same++
			if math.Abs(r.conf-want.Conf) > 0.01 || len(r.xs) != len(want.XS) {
				t.Errorf("%s line %d: conf %v (want %v), %d positions (want %d)", page.Page, i, r.conf, want.Conf, len(r.xs), len(want.XS))
				continue
			}
			for j := range r.xs {
				if !near(r.xs[j], want.XS[j], 1) {
					t.Errorf("%s line %d: position %d is %v, want %v", page.Page, i, j, r.xs[j], want.XS[j])
					break
				}
			}
		}
		t.Logf("%s: %d/%d lines read the same", page.Page, same, len(got))
		// goonnx's probabilities differ from onnxruntime's by up to 0.003 on
		// this net, enough to turn a near-tie in a line it cannot read anyway
		// (Arabic given to the Latin recogniser).
		if same < len(got)-1 {
			t.Errorf("%s: %d/%d lines read the same", page.Page, same, len(got))
		}
	}
}
