package ocria

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// testdata/ops.json is written by testdata/reference from LiteParse itself.

func synth(w, h, ch int) *img {
	m := newImg(w, h, ch)
	s := uint64(0x9e3779b97f4a7c15)
	for i := range m.pix {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		m.pix[i] = byte(s >> 24)
	}
	return m
}

func sum(b []byte) string {
	h := sha256.Sum256(b)
	return hex.EncodeToString(h[:])
}

type ops struct {
	Synth, Gray, Luma string
	Resize            []struct {
		W, H   int
		Area   string
		Linear string
		Gray   string `json:"gray_area"`
	}
	Crops []struct {
		Q    quad
		W, H int
		Sha  string
	}
	Hulls []struct {
		Pts     [][2]float32
		Rect    [5]float32
		Box     quad
		Ordered quad
	}
	Merge struct{ In, Out []quad }
	Latin []struct {
		In, Out     string
		Junk, Short bool
		Scripts     [4]int
	}
	Bidi []struct{ In, Out string }
	Otsu byte
}

func TestOpsMatchLiteParse(t *testing.T) {
	b, err := os.ReadFile("testdata/ops.json")
	if err != nil {
		t.Fatal(err)
	}
	var f ops
	if err := json.Unmarshal(b, &f); err != nil {
		t.Fatal(err)
	}
	m := synth(97, 61, 3)
	gray := m.meanGray()
	if sum(m.pix) != f.Synth || sum(gray.pix) != f.Gray || sum(m.gray().pix) != f.Luma {
		t.Fatal("grey conversions differ")
	}
	for _, r := range f.Resize {
		if sum(resizeArea(m, r.W, r.H).pix) != r.Area {
			t.Errorf("area resize to %dx%d differs", r.W, r.H)
		}
		if sum(resizeLinear(m, r.W, r.H).pix) != r.Linear {
			t.Errorf("linear resize to %dx%d differs", r.W, r.H)
		}
		if sum(resizeArea(gray, r.W, r.H).pix) != r.Gray {
			t.Errorf("grey area resize to %dx%d differs", r.W, r.H)
		}
	}
	for _, c := range f.Crops {
		got := cropQuad(m, c.Q)
		if got.w != c.W || got.h != c.H || sum(got.pix) != c.Sha {
			t.Errorf("crop %v: %dx%d, want %dx%d, or different pixels", c.Q, got.w, got.h, c.W, c.H)
		}
	}
	near := func(a, b quad) bool {
		for i := range a {
			if math.Abs(float64(a[i][0]-b[i][0])) > 1e-4 || math.Abs(float64(a[i][1]-b[i][1])) > 1e-4 {
				return false
			}
		}
		return true
	}
	for _, h := range f.Hulls {
		r := minAreaRect(h.Pts)
		if got := [5]float32{r.cx, r.cy, r.w, r.h, r.angle}; got != h.Rect {
			t.Errorf("minAreaRect(%v) = %v, want %v", h.Pts, got, h.Rect)
		}
		if got := boxPoints(r); !near(got, h.Box) || !near(orderQuad(got), h.Ordered) {
			t.Errorf("box points %v, want %v then %v", got, h.Box, h.Ordered)
		}
	}
	got := mergeCollinear(f.Merge.In, 0.6)
	if len(got) != len(f.Merge.Out) {
		t.Errorf("merged to %d boxes, want %d", len(got), len(f.Merge.Out))
	} else {
		for i := range got {
			if !near(got[i], f.Merge.Out[i]) {
				t.Errorf("merged box %d = %v, want %v", i, got[i], f.Merge.Out[i])
			}
		}
	}
	for _, c := range f.Latin {
		out := cleanLatin(c.In)
		if out != c.Out {
			t.Errorf("cleanLatin(%q) = %q, want %q", c.In, out, c.Out)
		}
		if isJunk(out, 0.7) != c.Junk || isShortToken(c.In) != c.Short {
			t.Errorf("%q: junk %v short %v", c.In, isJunk(out, 0.7), isShortToken(c.In))
		}
		for g := range 4 {
			if n := scriptChars(g, c.In); n != c.Scripts[g] {
				t.Errorf("scriptChars(%d, %q) = %d, want %d", g, c.In, n, c.Scripts[g])
			}
		}
	}
	for _, c := range f.Bidi {
		if out := visualToLogical(c.In); out != c.Out {
			t.Errorf("visualToLogical(%q) = %q, want %q", c.In, out, c.Out)
		}
	}
	var hist [256]float64
	for _, v := range gray.pix {
		hist[v]++
	}
	if o := otsu(&hist, float64(len(gray.pix))); o != f.Otsu {
		t.Errorf("otsu = %d, want %d", o, f.Otsu)
	}
}

// TestPagesMatchLiteParse compares whole pages with LiteParse's own output.
// The models and that output are under the model's licence, so neither is in
// the repository: see testdata/reference.
//
//	OCRKIT_OCRIA_MODELS=dir OCRKIT_OCRIA_REF=dir go test ./ocr/ocria
func TestPagesMatchLiteParse(t *testing.T) {
	models, ref := os.Getenv("OCRKIT_OCRIA_MODELS"), os.Getenv("OCRKIT_OCRIA_REF")
	if models == "" || ref == "" {
		t.Skip("set OCRKIT_OCRIA_MODELS and OCRKIT_OCRIA_REF")
	}
	e, err := Open(models)
	if err != nil {
		t.Fatal(err)
	}
	pages, _ := filepath.Glob(filepath.Join(ref, "*.json"))
	if len(pages) == 0 {
		t.Fatal("no reference pages")
	}
	for _, p := range pages {
		name := strings.TrimSuffix(filepath.Base(p), ".json")
		t.Run(name, func(t *testing.T) {
			f, err := os.Open(strings.TrimSuffix(p, ".json") + ".png")
			if err != nil {
				t.Fatal(err)
			}
			defer f.Close()
			page, _, err := image.Decode(f)
			if err != nil {
				t.Fatal(err)
			}
			var want []struct {
				Text       string
				BBox       [4]float64
				Confidence float64
			}
			b, _ := os.ReadFile(p)
			if err := json.Unmarshal(b, &want); err != nil {
				t.Fatal(err)
			}
			res, err := e.Read(page)
			if err != nil {
				t.Fatal(err)
			}
			// The recognisers are quantised: onnxruntime runs their layers
			// in integers and goonnx in floats, and a character or a
			// faint line can fall either way. onnxruntime differs from
			// itself in the same way with its integer fusions off.
			got := map[[4]float64]string{}
			for _, l := range res.Lines {
				got[[4]float64{l.BBox.X0, l.BBox.Y0, l.BBox.X1, l.BBox.Y1}] = l.Text
			}
			same, boxes := 0, 0
			for _, w := range want {
				text, ok := got[w.BBox]
				if !ok {
					t.Logf("no line at %v (%q)", w.BBox, w.Text)
					continue
				}
				boxes++
				if text == w.Text {
					same++
				}
			}
			t.Logf("%d lines (LiteParse %d): %d at the same box, %d with the same text", len(res.Lines), len(want), boxes, same)
			// Two sample pages have tables or formulas in print too small
			// to read, where LiteParse with its fusions off agrees with
			// itself on only 62% and 85% of lines.
			floor := 0.95
			switch {
			case strings.Contains(name, "arabic_health"):
				floor = 0.6
			case strings.Contains(name, "scientific_math"):
				floor = 0.78
			}
			if n := float64(len(want)); float64(boxes) < 0.99*n || float64(same) < floor*n {
				t.Errorf("too far from LiteParse")
			}
		})
	}
}
