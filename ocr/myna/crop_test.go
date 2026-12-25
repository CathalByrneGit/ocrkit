package myna

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"math"
	"slices"
	"testing"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

func floatBytes(v []float32) []byte {
	b := make([]byte, 0, 4*len(v))
	for _, f := range v {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(f))
	}
	return b
}

func digest(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func nearPlane(t *testing.T, what string, p cv.Plane, width int, sample []float64) {
	t.Helper()
	if p.W != width {
		t.Errorf("%s: width %d, want %d", what, p.W, width)
		return
	}
	worst := 0.0
	for i, want := range sample {
		worst = max(worst, math.Abs(float64(p.Pix[i*7])-want))
	}
	if worst > 1e-5 {
		t.Errorf("%s: differs by %g", what, worst)
	}
}

func TestCropsMatchMyna(t *testing.T) {
	var ref struct {
		Crops []struct {
			Centre  [][2]float32 `json:"centre"`
			H       float64      `json:"h"`
			Rows    int          `json:"rows"`
			Cols    int          `json:"cols"`
			Strip   string       `json:"strip"`
			Ink     string       `json:"ink"`
			Width   int          `json:"width"`
			X0      float64      `json:"x0"`
			SX      float64      `json:"sx"`
			Crop    []float64    `json:"crop"`
			HiWidth int          `json:"hi_width"`
			Hi      []float64    `json:"hi"`
		} `json:"crops"`
		Labels []struct {
			In   []string  `json:"in"`
			Text string    `json:"text"`
			XS   []float64 `json:"xs"`
		} `json:"labels"`
	}
	load(t, "testdata/crop_ops.json", &ref)
	g := readGray(t, "testdata/strips.png")
	for i, c := range ref.Crops {
		st := straighten(g, c.Centre, c.H)
		if st.H != c.Rows || st.W != c.Cols || digest(st.Pix) != c.Strip {
			t.Errorf("case %d: strip %dx%d differs (want %dx%d)", i, st.H, st.W, c.Rows, c.Cols)
			continue
		}
		ink := inkPlane(st, false)
		if digest(floatBytes(ink.Pix)) != c.Ink {
			t.Errorf("case %d: ink map differs", i)
		}
		l := cropLine(g, c.Centre, c.H)
		nearPlane(t, "crop", l.crop, c.Width, c.Crop)
		if l.x0 != c.X0 || math.Abs(l.sx-c.SX) > 1e-12 {
			t.Errorf("case %d: geometry %v %v, want %v %v", i, l.x0, l.sx, c.X0, c.SX)
		}
		nearPlane(t, "hi crop", resizeCrop(l.ink, 48), c.HiWidth, c.Hi)
	}
	for i, c := range ref.Labels {
		xs := make([]float64, len(c.In))
		for j := range xs {
			xs[j] = float64(j)*3 + 1
		}
		text, pos := labelText(slices.Clone(c.In), xs, true)
		if text != c.Text {
			t.Errorf("label %d: %+q, want %+q", i, text, c.Text)
			continue
		}
		if len(pos) != len(c.XS) {
			t.Errorf("label %d: %d positions, want %d", i, len(pos), len(c.XS))
			continue
		}
		for j := range pos {
			if math.Abs(pos[j]-c.XS[j]) > 1e-4 {
				t.Errorf("label %d: positions %v, want %v", i, pos, c.XS)
				break
			}
		}
	}
}
