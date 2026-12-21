package pleias

import (
	"math"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// det.py: dark-scan normalisation, the DetFast line and region detector and
// its decoding.

const detStride = 2

var regClasses = []string{"checkbox_on", "checkbox_off", "image", "signature", "stamp",
	"table", "barcode", "qr_code", "separator", "equation"}

// region is a non-text area the detector found.
type region struct {
	Cls   string
	BBox  ocr.Rect
	Score float64
}

// traceHook, when a test sets it, is told which of the rarer branches a
// page took. It is nil in normal use.
var traceHook func(branch string, taken bool)

// canvas is a letterboxed detector input: ink (1 - gray/255) top-left,
// zeros elsewhere, at scale S.
type canvas struct {
	H, W int
	Pix  []float32
	S    float64
}

// detOut is one detector run: core logits [h][w], distances [2][h][w] and
// region logits [10][h][w].
type detOut struct {
	core, dist, reg []float32
	h, w            int
}

// detCache is a first detector pass, kept so detectPage need not repeat it.
type detCache struct {
	can *canvas
	out detOut
}

func sigmoid64(x float32) float64 {
	v := math.Min(math.Max(float64(x), -40), 40)
	return float64(float32(1 / (1 + math.Exp(-v))))
}

// normalizeDarkMicrofilm lifts dim microfilm scans (p95 in [40, 200), p50
// in [25, 150)) to a p95 of 242; other pages are returned unchanged.
func normalizeDarkMicrofilm(g *gray) *gray {
	p := percentileU8(g.Pix, 50, 95)
	p50, p95 := p[0], p[1]
	if !(p95 >= 40 && p95 < 200 && p50 >= 25 && p50 < 150) {
		return g
	}
	f := 242.0 / p95
	out := newGray(g.W, g.H)
	for i, v := range g.Pix {
		out.Pix[i] = uint8(math.Min(math.Max(float64(v)*f, 0), 255))
	}
	return out
}

func letterbox(g *gray, H, W int) *canvas {
	s := math.Min(float64(H)/float64(g.H), float64(W)/float64(g.W))
	nh, nw := max(1, int(float64(g.H)*s)), max(1, int(float64(g.W)*s))
	c := &canvas{H: H, W: W, Pix: make([]float32, H*W), S: s}
	r := resizeArea(g, nw, nh)
	for y := 0; y < nh && y < H; y++ {
		for x := 0; x < nw && x < W; x++ {
			c.Pix[y*W+x] = 1 - float32(r.Pix[y*nw+x])/255
		}
	}
	return c
}

func (e *Engine) detect(c *canvas) (detOut, error) {
	out, err := e.run("det", onnx.FromFloats(c.Pix, 1, 1, c.H, c.W))
	if err != nil {
		return detOut{}, err
	}
	sh := out[0].Shape
	d := detOut{core: out[0].F, dist: out[1].F, h: sh[2], w: sh[3]}
	if len(out) > 2 {
		d.reg = out[2].F
	}
	return d, nil
}

// pixelsOf lists the pixels of component i inside its box.
func pixelsOf(lab []int32, w int, st [5]int, i int) (xs, ys []int) {
	for y := st[1]; y < st[1]+st[3]; y++ {
		for x := st[0]; x < st[0]+st[2]; x++ {
			if lab[y*w+x] == int32(i) {
				xs, ys = append(xs, x), append(ys, y)
			}
		}
	}
	return xs, ys
}

func threshold(logits []float32, thr float64) []uint8 {
	m := make([]uint8, len(logits))
	for i, v := range logits {
		if sigmoid64(v) > thr {
			m[i] = 1
		}
	}
	return m
}

// decodeBoxes is decode_boxes: one box per component of the core map.
func decodeBoxes(core, dist []float32, h, w int, thr float64) []ocr.Rect {
	n, lab, st := components(threshold(core, thr), w, h)
	var out []ocr.Rect
	for i := 1; i < n; i++ {
		if st[i][4] < 3 {
			continue
		}
		xs, ys := pixelsOf(lab, w, st[i], i)
		var top, bot float64
		for k := range xs {
			y := float64(ys[k]) + 0.5
			top += y - float64(dist[ys[k]*w+xs[k]])
			bot += y + float64(dist[h*w+ys[k]*w+xs[k]])
		}
		top, bot = top/float64(len(xs)), bot/float64(len(xs))
		lh := math.Max(1, bot-top)
		x, cw := float64(st[i][0]), float64(st[i][2])
		out = append(out, ocr.Rect{X0: (x - 0.15*lh) * detStride, Y0: top * detStride,
			X1: (x + cw + 0.15*lh) * detStride, Y1: bot * detStride})
	}
	return out
}

// slope is np.polyfit(xs, ys, 1)[0].
func slope(xs, ys []float64) float64 {
	var mx, my float64
	for i := range xs {
		mx += xs[i]
		my += ys[i]
	}
	mx, my = mx/float64(len(xs)), my/float64(len(xs))
	var sxy, sxx float64
	for i := range xs {
		sxy += (xs[i] - mx) * (ys[i] - my)
		sxx += (xs[i] - mx) * (xs[i] - mx)
	}
	return sxy / sxx
}

// decodeQuads is decode_quads: a box and a slanted quad per component.
func decodeQuads(core, dist []float32, h, w int, thr float64) ([]ocr.Rect, []ocr.Quad) {
	n, lab, st := components(threshold(core, thr), w, h)
	var boxes []ocr.Rect
	var quads []ocr.Quad
	d0 := func(x, y int) float64 { return float64(dist[y*w+x]) }
	d1 := func(x, y int) float64 { return float64(dist[h*w+y*w+x]) }
	for i := 1; i < n; i++ {
		x, cw, ch, a := st[i][0], st[i][2], st[i][3], st[i][4]
		if a < 3 {
			continue
		}
		ix, iy := pixelsOf(lab, w, st[i], i)
		N := float64(len(ix))
		xs, ys := make([]float64, len(ix)), make([]float64, len(ix))
		for k := range ix {
			xs[k], ys[k] = float64(ix[k])+0.5, float64(iy[k])+0.5
		}
		if ch >= 6 && ch >= 3*cw {
			var top, bot float64
			for k := range ix {
				top += ys[k] - d0(ix[k], iy[k])
				bot += ys[k] + d1(ix[k], iy[k])
			}
			top, bot = top/N, bot/N
			if bot-top >= 2.5*float64(cw)/0.4 {
				xc, th := float64(x)+float64(cw)/2, float64(cw)/0.4
				q := ocr.Quad{{X: (xc - th/2) * detStride, Y: top * detStride}, {X: (xc + th/2) * detStride, Y: top * detStride},
					{X: (xc + th/2) * detStride, Y: bot * detStride}, {X: (xc - th/2) * detStride, Y: bot * detStride}}
				boxes = append(boxes, ocr.Rect{X0: q[0].X, Y0: q[0].Y, X1: q[2].X, Y1: q[2].Y})
				quads = append(quads, q)
				continue
			}
		}
		k := 0.0
		if cw >= 4 {
			lo, hi := xs[0], xs[0]
			for _, v := range xs {
				lo, hi = math.Min(lo, v), math.Max(hi, v)
			}
			if hi > lo {
				k = slope(xs, ys)
			}
		}
		k = math.Max(-0.6, math.Min(0.6, k))
		var c0, top, bot float64
		for j := range ix {
			c0 += ys[j] - k*xs[j]
		}
		c0 /= N
		for j := range ix {
			top += ys[j] - d0(ix[j], iy[j]) - k*xs[j]
			bot += ys[j] + d1(ix[j], iy[j]) - k*xs[j]
		}
		top, bot = top/N-c0, bot/N-c0
		lh := math.Max(1, (bot-top)/math.Sqrt(1+k*k))
		xa, xb := float64(x)-0.15*lh, float64(x+cw)+0.15*lh
		q := ocr.Quad{{X: xa * detStride, Y: (c0 + k*xa + top) * detStride}, {X: xb * detStride, Y: (c0 + k*xb + top) * detStride},
			{X: xb * detStride, Y: (c0 + k*xb + bot) * detStride}, {X: xa * detStride, Y: (c0 + k*xa + bot) * detStride}}
		boxes = append(boxes, q.Bounds())
		quads = append(quads, q)
	}
	return boxes, quads
}

// decodeRegions is decode_regions: boxes of each region class, with the
// classes in close smoothed by an elliptic closing of that size first.
func decodeRegions(reg []float32, nk, h, w int, thr float64, close map[string]int) []region {
	var out []region
	for k := 0; k < nk && k < len(regClasses); k++ {
		plane := reg[k*h*w : (k+1)*h*w]
		m := threshold(plane, thr)
		if c, ok := close[regClasses[k]]; ok {
			m = closeEllipse(m, w, h, c, c)
		}
		n, lab, st := components(m, w, h)
		for i := 1; i < n; i++ {
			x, y, cw, ch, a := float64(st[i][0]), float64(st[i][1]), float64(st[i][2]), float64(st[i][3]), st[i][4]
			if a < 4 {
				continue
			}
			var sum float64
			for j, l := range lab {
				if l == int32(i) {
					sum += sigmoid64(plane[j])
				}
			}
			ex, ey := cw/0.8*0.1, ch/0.8*0.1
			out = append(out, region{Cls: regClasses[k], Score: sum / float64(a),
				BBox: ocr.Rect{X0: (x - ex) * detStride, Y0: (y - ey) * detStride, X1: (x + cw + ex) * detStride, Y1: (y + ch + ey) * detStride}})
		}
	}
	return out
}

// detectVerticalRules finds thin continuous vertical column rules: a 0/1
// map at image resolution.
func detectVerticalRules(g *gray) []uint8 {
	w, h := g.W, g.H
	b := adaptiveMean(g, 31, 12)
	vl := max(60, int(float64(h)*0.08))
	vr := openLine(b, w, h, vl, 0, 1)
	n, lab, st := components(vr, w, h)
	clean := make([]uint8, w*h)
	for i := 1; i < n; i++ {
		x, y, cw, ch := st[i][0], st[i][1], st[i][2], st[i][3]
		if cw <= 12 && ch >= vl && x > 15 && x+cw < w-15 {
			for yy := y; yy < y+ch; yy++ {
				for xx := x; xx < x+cw; xx++ {
					if lab[yy*w+xx] == int32(i) {
						clean[yy*w+xx] = 1
					}
				}
			}
		}
	}
	return clean
}

// roundKey is np.round(v, 1).
func roundKey(v float64) float64 { return math.RoundToEven(v*10) / 10 }

// boxKey is the qmap key of a box: tuple(np.round(b, 1)).
func boxKey(b ocr.Rect) [4]float64 {
	return [4]float64{roundKey(b.X0), roundKey(b.Y0), roundKey(b.X1), roundKey(b.Y1)}
}

func medianF32(v []float32) float64 {
	s := append([]float32(nil), v...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	n := len(s)
	if n%2 == 1 {
		return float64(s[n/2])
	}
	return float64((s[n/2-1] + s[n/2]) / 2)
}

// detCanvasSize is the detector canvas for a page, swapped to landscape for
// wide pages.
func (e *Engine) detCanvasSize(g *gray) (H, W int) {
	H, W = e.cfg.DetCanvas[0], e.cfg.DetCanvas[1]
	if e.cfg.DetLandscape && float64(g.W) > float64(g.H)*1.15 && H > W {
		H, W = W, H
	}
	return H, W
}

// detectPage is detect_page: text line boxes (rounded to 0.1 px, in
// detector order), their quads keyed by box, and regions.
func (e *Engine) detectPage(g *gray, cache *detCache) ([]ocr.Rect, map[[4]float64]ocr.Quad, []region, error) {
	cfg := e.cfg
	Hh, Ww := float64(g.H), float64(g.W)
	H0, W0 := e.detCanvasSize(g)
	var can *canvas
	var o detOut
	if cache != nil && cache.can.H == H0 && cache.can.W == W0 {
		can, o = cache.can, cache.out
	} else {
		can = letterbox(g, H0, W0)
		var err error
		if o, err = e.detect(can); err != nil {
			return nil, nil, nil, err
		}
	}
	s := can.S
	var regs []region
	if o.reg != nil {
		allow := map[string]bool{}
		for _, c := range cfg.RegionClasses {
			allow[c] = true
		}
		var closeMap map[string]int
		if cfg.RegClose != 0 {
			closeMap = map[string]int{"signature": cfg.RegClose, "stamp": cfg.RegClose}
		}
		for _, r := range decodeRegions(o.reg, len(o.reg)/(o.h*o.w), o.h, o.w, cfg.RegThr, closeMap) {
			if len(allow) > 0 && !allow[r.Cls] {
				continue
			}
			b := r.BBox
			r.BBox = ocr.Rect{X0: math.Max(0, b.X0/s), Y0: math.Max(0, b.Y0/s), X1: math.Min(Ww, b.X1/s), Y1: math.Min(Hh, b.Y1/s)}
			regs = append(regs, r)
		}
	}

	detThr := cfg.DetThr
	denseZoomed := false
	core, dist, fh, fw := o.core, o.dist, o.h, o.w
	if cfg.Adaptive {
		nb0 := 0
		var mh float64
		if cfg.AdaptiveCore {
			var hh []float32
			for i, v := range core {
				if sigmoid64(v) > detThr {
					hh = append(hh, (dist[i]+dist[fh*fw+i])*2)
				}
			}
			if len(hh) > 50 {
				nb0, mh = 8, medianF32(hh)
			}
		} else {
			b0 := decodeBoxes(core, dist, fh, fw, detThr)
			nb0 = len(b0)
			hs := make([]float64, len(b0))
			for i, b := range b0 {
				hs[i] = b.Y1 - b.Y0
			}
			if nb0 > 0 {
				mh = medianF(hs)
			}
		}
		minB0 := 8
		if math.Max(Hh, Ww) >= 2400 {
			minB0 = 4
		}
		if nb0 >= minB0 {
			dense := mh < cfg.AdaptiveDenseTrig
			amax := float64(cfg.AdaptiveMax)
			if math.Max(Hh, Ww) >= 2400 || dense {
				amax = math.Max(amax, 2560)
			}
			amh := cfg.AdaptiveMH
			if dense {
				amh = cfg.AdaptiveMHDense
			}
			k := math.Min(amax/math.Max(Hh, Ww), amh/math.Max(mh, 1)*s) / s
			if k > 1.15 && (cfg.AdaptiveTrig <= 0 || mh < cfg.AdaptiveTrig) {
				nh := int(math.Ceil(Hh*s*k/32) * 32)
				nw := int(math.Ceil(Ww*s*k/32) * 32)
				can = letterbox(g, nh, nw)
				s = can.S
				o2, err := e.detect(can)
				if err != nil {
					return nil, nil, nil, err
				}
				core, dist, fh, fw = o2.core, o2.dist, o2.h, o2.w
				denseZoomed = dense
				if dense {
					detThr = cfg.DetDenseThr
				}
			}
		}
	}

	if traceHook != nil {
		traceHook("det_dense", denseZoomed)
	}
	if denseZoomed && cfg.DetColRuleCut {
		vr := detectVerticalRules(g)
		any := false
		for _, v := range vr {
			if v != 0 {
				any = true
				break
			}
		}
		if traceHook != nil {
			traceHook("det_dense_colrule", any)
		}
		if any {
			core = append([]float32(nil), core...)
			vrc := make([]uint8, can.H*can.W)
			nhI, nwI := max(1, int(Hh*s)), max(1, int(Ww*s))
			v255 := &gray{W: g.W, H: g.H, Pix: make([]uint8, len(vr))}
			for i, v := range vr {
				v255.Pix[i] = v * 255
			}
			r := resizeArea(v255, nwI, nhI)
			for y := 0; y < nhI && y < can.H; y++ {
				for x := 0; x < nwI && x < can.W; x++ {
					if r.Pix[y*nwI+x] > 0 {
						vrc[y*can.W+x] = 1
					}
				}
			}
			pool := make([]uint8, fh*fw)
			for y := 0; y < fh; y++ {
				for x := 0; x < fw; x++ {
					v := vrc[2*y*can.W+2*x] | vrc[2*y*can.W+2*x+1] | vrc[(2*y+1)*can.W+2*x] | vrc[(2*y+1)*can.W+2*x+1]
					pool[y*fw+x] = v
				}
			}
			pool = dilateRect(pool, fw, fh, 3, 5)
			for i, v := range pool {
				if v > 0 {
					core[i] = -10
				}
			}
		}
	}

	quads := map[[4]float64]ocr.Quad{}
	var boxes []ocr.Rect
	clip := func(b ocr.Rect) ocr.Rect {
		return ocr.Rect{X0: math.Max(0, b.X0/s), Y0: math.Max(0, b.Y0/s), X1: math.Min(Ww, b.X1/s), Y1: math.Min(Hh, b.Y1/s)}
	}
	if cfg.Slant {
		bs, qs := decodeQuads(core, dist[:2*fh*fw], fh, fw, detThr)
		for i, b := range bs {
			key := boxKey(clip(b))
			if _, seen := quads[key]; !seen {
				boxes = append(boxes, ocr.Rect{X0: key[0], Y0: key[1], X1: key[2], Y1: key[3]})
			}
			var q ocr.Quad
			for j, p := range qs[i] {
				q[j] = ocr.Point{X: p.X / s, Y: p.Y / s}
			}
			quads[key] = q
		}
	} else {
		for _, b := range decodeBoxes(core, dist, fh, fw, detThr) {
			boxes = append(boxes, clip(b))
		}
	}
	return boxes, quads, regs, nil
}
