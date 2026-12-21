package pleias

import (
	"math"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// route.py: the page-level router that says, for each line, which script
// group reads it, whether it is maths or handwriting, and whether it is
// text at all.

// routing is the router's verdict on a page's lines.
type routing struct {
	Script  [][4]float32 // base, cjk, rtl, world
	Math    []float32
	Hand    []float32
	DocHM   [2]float32 // page handwriting score, maths page flag
	NonText []bool
}

// tightenStripBox trims solid white (>= 252) bands around a single-line
// crop, leaving a small pad; anything else is returned unchanged.
func tightenStripBox(g *gray, b ocr.Rect) ocr.Rect {
	ix0, iy0 := max(0, int(math.Floor(b.X0))), max(0, int(math.Floor(b.Y0)))
	ix1, iy1 := min(g.W, int(math.Ceil(b.X1))), min(g.H, int(math.Ceil(b.Y1)))
	sw, sh := ix1-ix0, iy1-iy0
	if sw <= 0 || sh <= 0 || sw*sh < 64 {
		return b
	}
	rows, cols := make([]bool, sh), make([]bool, sw)
	for y := 0; y < sh; y++ {
		for x := 0; x < sw; x++ {
			if g.Pix[(iy0+y)*g.W+ix0+x] < 252 {
				rows[y], cols[x] = true, true
			}
		}
	}
	first := func(v []bool) int {
		for i, ok := range v {
			if ok {
				return i
			}
		}
		return -1
	}
	last := func(v []bool) int {
		for i := len(v) - 1; i >= 0; i-- {
			if v[i] {
				return i + 1
			}
		}
		return -1
	}
	ty0, tx0 := first(rows), first(cols)
	if ty0 < 0 || tx0 < 0 {
		return b
	}
	ty1, tx1 := last(rows), last(cols)
	th, tw := ty1-ty0, tx1-tx0
	if th < 8 || tw < 8 {
		return b
	}
	if float64(th) >= 0.85*float64(sh) && float64(tw) >= 0.85*float64(sw) {
		return b
	}
	pad := math.Max(2, 0.08*float64(th))
	return ocr.Rect{
		X0: math.Max(0, float64(ix0+tx0)-pad), Y0: math.Max(0, float64(iy0+ty0)-pad),
		X1: math.Min(float64(g.W), float64(ix0+tx1)+pad), Y1: math.Min(float64(g.H), float64(iy0+ty1)+pad),
	}
}

// cropRouteLine is crop_route_line (window 1, dark_line off): the box padded
// by 0.3 line heights left and right and 0.2 above and below, on white,
// resized to 32 px high and at most maxW wide, as ink (1 - gray/255).
func cropRouteLine(g *gray, b ocr.Rect, maxW int) ([]float32, int) {
	const height = 32
	padY := (1*(1.0+2.0*0.2) - 1.0) / 2.0
	padX := 0.3
	h := math.Max(1, b.Y1-b.Y0)
	X0, X1, Y0, Y1 := b.X0-padX*h, b.X1+padX*h, b.Y0-padY*h, b.Y1+padY*h
	ix0, iy0 := int(math.Floor(X0)), int(math.Floor(Y0))
	ix1, iy1 := int(math.Ceil(X1)), int(math.Ceil(Y1))
	cw, ch := max(1, ix1-ix0), max(1, iy1-iy0)
	crop := newGray(cw, ch)
	for i := range crop.Pix {
		crop.Pix[i] = 255
	}
	sx0, sy0, sx1, sy1 := max(0, ix0), max(0, iy0), min(g.W, ix1), min(g.H, iy1)
	for y := sy0; y < sy1; y++ {
		copy(crop.Pix[(y-iy0)*cw+sx0-ix0:(y-iy0)*cw+sx1-ix0], g.Pix[y*g.W+sx0:y*g.W+sx1])
	}
	outW := max(8, min(maxW, roundEven(float64(cw)*height/float64(ch))))
	var r *gray
	if ch > height {
		r = resizeArea(crop, outW, height)
	} else {
		r = resizeLinear(crop, outW, height)
	}
	ink := make([]float32, len(r.Pix))
	for i, v := range r.Pix {
		ink[i] = 1 - float32(v)/255
	}
	return ink, outW
}

func percentileF32(v []float32, q float64) float64 {
	s := make([]float64, len(v))
	for i, x := range v {
		s[i] = float64(x)
	}
	sort.Float64s(s)
	return percentile(s, q)
}

// route is UnifiedRouterV2.route.
func (e *Engine) route(g *gray, boxes []ocr.Rect, strip bool) (routing, error) {
	n := len(boxes)
	rt := routing{Script: make([][4]float32, n), Math: make([]float32, n), Hand: make([]float32, n), NonText: make([]bool, n)}
	for i := range rt.Script {
		rt.Script[i][0] = 1
	}
	eff := boxes
	if strip && n == 1 {
		eff = []ocr.Rect{tightenStripBox(g, boxes[0])}
	}
	hs := make([]float64, len(eff))
	for i, b := range eff {
		hs[i] = math.Max(1, b.Y1-b.Y0)
	}
	sort.Float64s(hs)
	mh := 1.0
	if len(hs) > 0 {
		mh = hs[len(hs)/2]
	}
	type crop struct {
		ink []float32
		w   int
	}
	var keep []int
	var crops []crop
	var geo []float32
	for i, b := range eff {
		if b.X1 <= b.X0+1 || b.Y1 <= b.Y0+1 {
			continue
		}
		ink, w := cropRouteLine(g, b, e.cfg.RouteMaxW)
		keep = append(keep, i)
		crops = append(crops, crop{ink, w})
		var sum float64
		for _, v := range ink {
			sum += float64(v)
		}
		con := percentileF32(ink, 95) - percentileF32(ink, 5)
		W, H := float64(g.W), float64(g.H)
		geo = append(geo, float32(b.X0/W), float32(b.Y0/H), float32(b.X1/W), float32(b.Y1/H),
			float32(math.Min(4, (b.Y1-b.Y0)/mh)), float32((b.X1-b.X0)/W), float32(sum/float64(len(ink))), float32(con))
	}
	if len(keep) == 0 {
		return rt, nil
	}
	order := make([]int, len(crops))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return crops[order[a]].w < crops[order[b]].w })
	const D = 128
	emb := make([]float32, len(crops)*D)
	for k := 0; k < len(order); k += 384 {
		idx := order[k:min(k+384, len(order))]
		mw := 0
		for _, i := range idx {
			mw = max(mw, crops[i].w)
		}
		Wm := max(32, (mw+7)/8*8)
		x := make([]float32, len(idx)*32*Wm)
		ws := make([]int64, len(idx))
		for j, i := range idx {
			c := crops[i]
			ws[j] = int64(c.w)
			for y := 0; y < 32; y++ {
				copy(x[(j*32+y)*Wm:(j*32+y)*Wm+c.w], c.ink[y*c.w:(y+1)*c.w])
			}
		}
		out, err := e.run("route_v2_enc", onnx.FromFloats(x, len(idx), 1, 32, Wm), onnx.FromInts(ws, len(idx)))
		if err != nil {
			return rt, err
		}
		for j, i := range idx {
			copy(emb[i*D:(i+1)*D], out[0].F[j*D:(j+1)*D])
		}
	}
	nk := len(keep)
	out, err := e.run("route_v2_page", onnx.FromFloats(emb, nk, D), onnx.FromFloats(geo, nk, 8))
	if err != nil {
		return rt, err
	}
	for j, i := range keep {
		p := softmax64(out[0].F[j*5 : (j+1)*5])
		am := 0
		for k := range p {
			if p[k] > p[am] {
				am = k
			}
		}
		for k := 0; k < 4; k++ {
			rt.Script[i][k] = float32(p[k])
		}
		rt.NonText[i] = am == 4
		rt.Hand[i] = float32(sigmoid64(out[1].F[j]))
		rt.Math[i] = float32(sigmoid64(out[2].F[j]))
	}
	rt.DocHM[0] = float32(sigmoid64(out[3].F[0]))
	nMath, anyText := 0, false
	for i := range rt.Math {
		if !rt.NonText[i] {
			anyText = true
			if rt.Math[i] >= 0.5 {
				nMath++
			}
		}
	}
	if anyText && nMath >= 2 {
		rt.DocHM[1] = 1
	}
	return rt, nil
}
