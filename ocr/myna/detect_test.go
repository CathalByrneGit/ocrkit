package myna

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	"image/draw"
	"image/png"
	"math"
	"os"
	"slices"
	"testing"
)

// The fixtures are written by testdata/reference.py from myna-ocr itself.

type refLine struct {
	Centre [][2]float64
	H      float64
	Score  float64
	Box    [4]float64
}

func readGray(t *testing.T, path string) *image.Gray {
	f, err := os.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	g := image.NewGray(img.Bounds())
	draw.Draw(g, g.Bounds(), img, img.Bounds().Min, draw.Src)
	return g
}

func load(t *testing.T, path string, v any) {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		t.Fatal(err)
	}
}

func near(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestDecodeAndColumnsMatchMyna(t *testing.T) {
	var f struct {
		Decode []struct {
			H, W        int
			Out         []float32
			Raw, Joined []refLine
		}
		Resize []struct {
			W, H int
			Sha  string
		}
		Splits []struct {
			Page                              string
			Lines, Gutters, Aligned, Channels []refLine
		}
	}
	load(t, "testdata/detect_ops.json", &f)
	noise := readGray(t, "testdata/noise.png")
	for _, r := range f.Resize {
		sum := sha256.Sum256(resizeGray(noise, r.W, r.H, float64(r.W)/97).Pix)
		if hex.EncodeToString(sum[:]) != r.Sha {
			t.Errorf("resize to %dx%d differs from OpenCV", r.W, r.H)
		}
	}
	for _, c := range f.Decode {
		for _, v := range []struct {
			join bool
			want []refLine
		}{{false, c.Raw}, {true, c.Joined}} {
			got := decode(c.Out, c.H, c.W, v.join)
			if len(got) != len(v.want) {
				t.Fatalf("join %v: %d lines, want %d", v.join, len(got), len(v.want))
			}
			for i, w := range v.want {
				g := got[i]
				ok := near(float64(g.h), w.H, 1e-3) && near(float64(g.score), w.Score, 1e-5) && len(g.centre) == len(w.Centre)
				for k := 0; ok && k < len(w.Centre); k++ {
					ok = near(float64(g.centre[k][0]), w.Centre[k][0], 1e-3) && near(float64(g.centre[k][1]), w.Centre[k][1], 1e-3)
				}
				if !ok {
					t.Errorf("join %v line %d: h %v score %v %v\n want %v %v %v", v.join, i, g.h, g.score, g.centre, w.H, w.Score, w.Centre)
				}
			}
		}
	}
	for _, s := range f.Splits {
		g := readGray(t, "testdata/"+s.Page)
		var in []Line
		for _, l := range s.Lines {
			line := Line{H: l.H, Score: l.Score}
			for _, p := range l.Centre {
				line.Centre = append(line.Centre, [2]float32{float32(p[0]), float32(p[1])})
			}
			for i, v := range l.Box {
				line.Box[i] = float32(v)
			}
			in = append(in, line)
		}
		for name, c := range map[string]struct {
			got  []Line
			want []refLine
		}{
			"gutters": {splitGutters(g, in), s.Gutters},
			"aligned": {splitAligned(g, in), s.Aligned},
			// the reference lowers the 200-line floor to reach this page
			"channels": {splitChannels(g, in, 4), s.Channels},
		} {
			compareLines(t, name, c.got, c.want, 1e-2, false)
		}
	}
}

func compareLines(t *testing.T, name string, got []Line, want []refLine, tol float64, unordered bool) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d lines, want %d", name, len(got), len(want))
		for _, w := range want {
			if !slices.ContainsFunc(got, func(g Line) bool { return near(float64(g.Box[0]), w.Box[0], 3) && near(float64(g.Box[1]), w.Box[1], 3) }) {
				t.Logf("  missing %v", w.Box)
			}
		}
		for _, g := range got {
			if !slices.ContainsFunc(want, func(w refLine) bool {
				return near(float64(g.Box[0]), w.Box[0], 3) && near(float64(g.Box[1]), w.Box[1], 3)
			}) {
				t.Logf("  extra %v", g.Box)
			}
		}
		return
	}
	bad := 0
	for i, w := range want {
		match := func(g Line) bool {
			ok := near(g.H, w.H, tol)
			for k := range w.Box {
				ok = ok && near(float64(g.Box[k]), w.Box[k], tol)
			}
			return ok
		}
		ok := match(got[i])
		for j := 0; unordered && !ok && j < len(got); j++ {
			ok = match(got[j])
		}
		if !ok {
			if bad++; bad <= 3 {
				t.Errorf("%s line %d: %v %v, want %v %v", name, i, got[i].Box, got[i].H, w.Box, w.H)
			}
		}
	}
	if bad > 0 {
		t.Errorf("%s: %d of %d lines differ", name, bad, len(want))
	}
}

// The models are Apache-2.0 but not in the repository.
func TestDetectorMatchesMynaOnPages(t *testing.T) {
	models := os.Getenv("OCRKIT_MYNA_MODELS")
	if models == "" {
		t.Skip("set OCRKIT_MYNA_MODELS")
	}
	d, err := openDetector(models)
	if err != nil {
		t.Fatal(err)
	}
	var pages []struct {
		Page  string
		Lines []refLine
	}
	load(t, "testdata/detect_pages.json", &pages)
	for _, p := range pages {
		got, err := d.detect(readGray(t, "../../layout/pleias/testdata/"+p.Page))
		if err != nil {
			t.Fatal(err)
		}
		// lines that start in one column sort by the last bit of their
		// height, so only the set of lines is compared
		compareLines(t, p.Page, got, p.Lines, 0.5, true)
	}
}
