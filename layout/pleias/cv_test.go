package pleias

import (
	"encoding/base64"
	"encoding/json"
	"math"
	"os"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

type cvArr struct {
	Shape []int  `json:"shape"`
	Data  string `json:"data"`
}

func (a cvArr) bytes(t *testing.T) []uint8 {
	b, err := base64.StdEncoding.DecodeString(a.Data)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func (a cvArr) gray(t *testing.T) *gray {
	return &gray{W: a.Shape[1], H: a.Shape[0], Pix: a.bytes(t)}
}

type cvCase struct {
	Op     string          `json:"op"`
	Name   string          `json:"name"`
	In     cvArr           `json:"in"`
	W      int             `json:"w"`
	H      int             `json:"h"`
	Src    [][2]float64    `json:"src"`
	M      [3][3]float64   `json:"m"`
	N      int             `json:"n"`
	Labels []int32         `json:"labels"`
	Stats  [][5]int        `json:"stats"`
	Block  int             `json:"block"`
	C      float64         `json:"c"`
	KW     int             `json:"kw"`
	KH     int             `json:"kh"`
	Q      []float64       `json:"q"`
	Out    json.RawMessage `json:"out"`
}

func loadCV2Cases(t *testing.T) []cvCase {
	b, err := os.ReadFile("testdata/engine/cv2ops.json")
	if err != nil {
		t.Fatal(err)
	}
	var cs []cvCase
	if err := json.Unmarshal(b, &cs); err != nil {
		t.Fatal(err)
	}
	return cs
}

func sameBytes(t *testing.T, name string, got, want []uint8, w int) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d bytes, want %d", name, len(got), len(want))
	}
	bad := 0
	for i := range got {
		if got[i] != want[i] {
			if bad < 5 {
				t.Errorf("%s: at (%d,%d) got %d want %d", name, i%w, i/w, got[i], want[i])
			}
			bad++
		}
	}
	if bad > 0 {
		t.Errorf("%s: %d of %d differ", name, bad, len(got))
	}
}

func TestCV2Vectors(t *testing.T) {
	for _, c := range loadCV2Cases(t) {
		name := c.Op + " " + c.Name
		var outArr cvArr
		if c.Op != "components" && c.Op != "percentile" {
			if err := json.Unmarshal(c.Out, &outArr); err != nil {
				t.Fatal(err)
			}
		}
		switch c.Op {
		case "resize_area":
			sameBytes(t, name, resizeArea(c.In.gray(t), c.W, c.H).Pix, outArr.bytes(t), c.W)
		case "resize_cubic":
			sameBytes(t, name, resizeCubic(c.In.gray(t), c.W, c.H).Pix, outArr.bytes(t), c.W)
		case "warp_white":
			sameBytes(t, name, warpWhite(c.In.gray(t), cvMatrix(c.M), c.W, c.H).Pix, outArr.bytes(t), c.W)
		case "polygon":
			pts := make([]ocr.Point, len(c.Src))
			for i, p := range c.Src {
				pts[i] = ocr.Point{X: p[0], Y: p[1]}
			}
			sameBytes(t, name, polygonMask(pts, c.W, c.H), outArr.bytes(t), c.W)
		case "resize_linear":
			sameBytes(t, name, resizeLinear(c.In.gray(t), c.W, c.H).Pix, outArr.bytes(t), c.W)
		case "warp":
			dst := [4][2]float32{{0, 0}, {float32(c.W), 0}, {float32(c.W), float32(c.H)}, {0, float32(c.H)}}
			var src [4][2]float32
			for i, p := range c.Src {
				src[i] = [2]float32{float32(p[0]), float32(p[1])}
			}
			m := perspective(src, dst)
			for i := 0; i < 9; i++ {
				if want := c.M[i/3][i%3]; math.Abs(m[i]-want) > 1e-9*math.Max(1, math.Abs(want)) {
					t.Errorf("%s: matrix[%d] = %v, want %v", name, i, m[i], want)
				}
			}
			sameBytes(t, name, warp(c.In.gray(t), cvMatrix(c.M), c.W, c.H).Pix, outArr.bytes(t), c.W)
		case "components":
			g := c.In.gray(t)
			n, lab, st := components(g.Pix, g.W, g.H)
			if n != c.N {
				t.Fatalf("%s: %d labels, want %d", name, n, c.N)
			}
			for i := range lab {
				if lab[i] != c.Labels[i] {
					t.Fatalf("%s: label at %d = %d, want %d", name, i, lab[i], c.Labels[i])
				}
			}
			for i := range st {
				if st[i] != c.Stats[i] {
					t.Errorf("%s: stats[%d] = %v, want %v", name, i, st[i], c.Stats[i])
				}
			}
		case "adaptive_mean":
			g := c.In.gray(t)
			sameBytes(t, name, adaptiveMean(g, c.Block, c.C), outArr.bytes(t), g.W)
		case "close_ellipse":
			g := c.In.gray(t)
			sameBytes(t, name, closeEllipse(g.Pix, g.W, g.H, c.KW, c.KH), outArr.bytes(t), g.W)
		case "dilate_rect":
			g := c.In.gray(t)
			sameBytes(t, name, dilateRect(g.Pix, g.W, g.H, c.KW, c.KH), outArr.bytes(t), g.W)
		case "percentile":
			var want []float64
			if err := json.Unmarshal(c.Out, &want); err != nil {
				t.Fatal(err)
			}
			got := percentileU8(c.In.bytes(t), c.Q...)
			for i := range want {
				if math.Abs(got[i]-want[i]) > 1e-9 {
					t.Errorf("%s: q%v = %v, want %v", name, c.Q[i], got[i], want[i])
				}
			}
		default:
			t.Fatalf("unknown op %q", c.Op)
		}
	}
}

func cvMatrix(m [3][3]float64) (out [9]float64) {
	for i := range out {
		out[i] = m[i/3][i%3]
	}
	return out
}
