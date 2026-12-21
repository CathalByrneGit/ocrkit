package pleias

import (
	"math"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Orient2 is what the orientation models decided, as predict_image
// reports it under page.orient2.
type Orient2 struct {
	PageK     int     `json:"page_k"`
	PageP     float64 `json:"page_p"`
	Lines     int     `json:"lines"`
	P180Mean  float64 `json:"p180_mean"`
	P180Share float64 `json:"p180_share"`
	Flip      bool    `json:"flip"`
}

func softmax64(v []float32) []float64 {
	m := math.Inf(-1)
	for _, x := range v {
		m = math.Max(m, float64(x))
	}
	out := make([]float64, len(v))
	var s float64
	for i, x := range v {
		out[i] = math.Exp(float64(x) - m)
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

// orientPage is orient_page: which quarter turn (0-3) the page model
// thinks the page has, and how sure it is.
func (e *Engine) orientPage(g *gray) (int, float64, error) {
	const size = 512
	sc := float64(size) / float64(max(g.H, g.W))
	tw, th := max(1, int(float64(g.W)*sc)), max(1, int(float64(g.H)*sc))
	t := resizeArea(g, tw, th)
	x := make([]float32, size*size)
	for y := 0; y < size; y++ {
		for xx := 0; xx < size; xx++ {
			v := uint8(255)
			if y < th && xx < tw {
				v = t.Pix[y*tw+xx]
			}
			x[y*size+xx] = 1 - float32(v)/255
		}
	}
	out, err := e.run("orient2_page", onnx.FromFloats(x, 1, 1, size, size))
	if err != nil {
		return 0, 0, err
	}
	p := softmax64(out[0].F[:4])
	k := 0
	for i := range p {
		if p[i] > p[k] {
			k = i
		}
	}
	return k, p[k], nil
}

// lineFlipVote is line_flip_vote: up to 30 long lines, read by the line
// model, vote on whether the page is upside down. It returns the number of
// voting lines, the mean flip probability, the share above 0.5, and the
// first detector pass for detectPage to reuse.
func (e *Engine) lineFlipVote(g *gray) (int, float64, float64, *detCache, error) {
	Hh, Ww := float64(g.H), float64(g.W)
	H0, W0 := e.detCanvasSize(g)
	can := letterbox(g, H0, W0)
	o, err := e.detect(can)
	if err != nil {
		return 0, 0, 0, nil, err
	}
	cache := &detCache{can: can, out: o}
	canV, oV := can, o
	if e.cfg.Adaptive {
		var hh []float32
		for i, v := range o.core {
			if sigmoid64(v) > 0.5 {
				hh = append(hh, (o.dist[i]+o.dist[o.h*o.w+i])*2)
			}
		}
		if len(hh) > 50 {
			mh := medianF32(hh)
			if mh < 8 {
				amax := math.Max(float64(e.cfg.AdaptiveMax), 2560)
				s := can.S
				k := math.Min(amax/math.Max(Hh, Ww), 20/math.Max(mh, 1)*s) / s
				if traceHook != nil {
					traceHook("vote_zoom", k > 1.15)
				}
				if k > 1.15 {
					nh := int(math.Ceil(Hh*s*k/32) * 32)
					nw := int(math.Ceil(Ww*s*k/32) * 32)
					canV = letterbox(g, nh, nw)
					if oV, err = e.detect(canV); err != nil {
						return 0, 0, 0, nil, err
					}
				}
			}
		}
	}
	var bs []ocr.Rect
	for _, b := range decodeBoxes(oV.core, oV.dist, oV.h, oV.w, 0.5) {
		s := canV.S
		b = ocr.Rect{X0: b.X0 / s, Y0: b.Y0 / s, X1: b.X1 / s, Y1: b.Y1 / s}
		if b.X1-b.X0 > 3*(b.Y1-b.Y0) && b.Y1-b.Y0 >= 6 {
			bs = append(bs, b)
		}
	}
	sort.SliceStable(bs, func(i, j int) bool { return bs[i].X1-bs[i].X0 > bs[j].X1-bs[j].X0 })
	if len(bs) > 30 {
		bs = bs[:30]
	}
	var cs []*gray
	for _, b := range bs {
		c := cropBox(g, b, 32, 4096)
		if c == nil || c.W < 12 {
			continue
		}
		p := percentileU8(c.Pix, 5, 95)
		lo, hi := p[0], p[1]
		if hi-lo >= 15 && hi < 220 {
			f := 245.0 / math.Max(hi-lo, 1)
			for i, v := range c.Pix {
				c.Pix[i] = uint8(math.Min(math.Max((float64(v)-lo)*f, 0), 255))
			}
		}
		if c.W > 384 {
			x0 := (c.W - 384) / 2
			cc := newGray(384, c.H)
			for y := 0; y < c.H; y++ {
				copy(cc.Pix[y*384:(y+1)*384], c.Pix[y*c.W+x0:])
			}
			c = cc
		}
		cs = append(cs, c)
	}
	if len(cs) == 0 {
		return 0, 0, 0, cache, nil
	}
	mw := 0
	for _, c := range cs {
		mw = max(mw, c.W)
	}
	W := max(16, (mw+15)/16*16)
	x := make([]float32, len(cs)*32*W)
	ws := make([]int64, len(cs))
	for i, c := range cs {
		ws[i] = int64(c.W)
		for y := 0; y < 32; y++ {
			for xx := 0; xx < c.W; xx++ {
				x[(i*32+y)*W+xx] = 1 - float32(c.Pix[y*c.W+xx])/255
			}
		}
	}
	out, err := e.run("orient2_line", onnx.FromFloats(x, len(cs), 1, 32, W), onnx.FromInts(ws, len(cs)))
	if err != nil {
		return 0, 0, 0, nil, err
	}
	var sum float64
	n := 0
	for _, v := range out[0].F[:len(cs)] {
		p := sigmoid64(v)
		sum += p
		if p > 0.5 {
			n++
		}
	}
	return len(cs), sum / float64(len(cs)), float64(n) / float64(len(cs)), cache, nil
}

// orient is predict_image's orientation step: the page model's 90/270
// verdict, checked by the line vote, then the 180 flip vote. It returns the
// upright page, its rotation (quarter turns counter-clockwise from the
// input), the decision, and a detector pass detectPage can reuse.
func (e *Engine) orient(g *gray) (*gray, int, Orient2, *detCache, error) {
	cfg := e.cfg
	pk, pp, err := e.orientPage(g)
	if err != nil {
		return nil, 0, Orient2{}, nil, err
	}
	orig := g
	rotK := 0
	if (pk == 1 || pk == 3) && pp >= cfg.Orient2Thr {
		rotK = pk
		g = rot90(g, pk)
	}
	nl, pm, sh, cache, err := e.lineFlipVote(g)
	if err != nil {
		return nil, 0, Orient2{}, nil, err
	}
	if (rotK == 1 || rotK == 3) && nl < cfg.Orient2MinLines {
		nl0, pm0, sh0, c0, err := e.lineFlipVote(orig)
		if err != nil {
			return nil, 0, Orient2{}, nil, err
		}
		if nl0 > nl {
			rotK, g = 0, orig
			nl, pm, sh, cache = nl0, pm0, sh0, c0
		}
	}
	var flip bool
	if nl >= cfg.Orient2MinLines {
		flip = pm >= cfg.Orient2Vote && sh >= cfg.Orient2Vote
	} else {
		flip = pk == 2 && pp >= 0.98
	}
	if flip {
		rotK = (rotK + 2) % 4
		g = rot90(g, 2)
		cache = nil
	}
	return g, rotK, Orient2{PageK: pk, PageP: pp, Lines: nl, P180Mean: pm, P180Share: sh, Flip: flip}, cache, nil
}
