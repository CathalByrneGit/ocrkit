// Package myna is a Go port of the myna-ocr document reader (PyPI myna-ocr
// 1.0.0, Apache-2.0). This stage finds text lines: detect.py's network,
// decoding and column splitting.
package myna

import (
	"image"
	"math"
	"path/filepath"
	"slices"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

const (
	outStride     = 2
	inputMultiple = 32
	endShrink     = 0.15
	heightPct     = 60
	detLong       = 1024
	detLongMax    = 2048
	smallH        = 9.0 // pixels at the detector's scale
	targetH       = 16.0
	detHyst       = float32(0.3)

	bigMaxLines = 60
	bigH        = 2 * targetH
	darkShare   = 0.15
)

// Line is a text line: its centre polyline in page pixels, left to right,
// its body height, and the box of the band around it.
type Line struct {
	Centre [][2]float32
	H      float64
	Score  float64
	Box    [4]float32
}

// rawLine is a line at the network's scale.
type rawLine struct {
	centre   [][2]float32
	h, score float32
}

func median(v []float64) float64 {
	s := slices.Clone(v)
	slices.Sort(s)
	n := len(s)
	if n == 0 {
		return math.NaN()
	}
	return (s[(n-1)/2] + s[n/2]) / 2
}

// percentile is numpy's linear method, in float32, of sorted values.
func percentile(v []float32) float32 {
	q := float32(heightPct) / float32(100)
	vi := float32(len(v)-1) * q
	prev := float32(math.Floor(float64(vi)))
	gamma := vi - prev
	a := v[int(prev)]
	b := v[min(int(prev)+1, len(v)-1)]
	d := b - a
	if gamma >= 0.5 {
		return b - float32(d*(1-gamma))
	}
	return a + float32(d*gamma)
}

// decode turns the network's output (logit, centre offset, log height, each
// h by w) into lines.
func decode(out []float32, h, w int, join bool) []rawLine {
	n := h * w
	prob := make([]float32, n)
	mask := make([]bool, n)
	for i := range n {
		prob[i] = 1 / (1 + float32(math.Exp(float64(-out[i]))))
		mask[i] = prob[i] > 0.5
	}
	// a seed run grows along its row through fainter probability
	for y := range h {
		for x := 0; x < w; {
			if prob[y*w+x] <= detHyst {
				x++
				continue
			}
			end, seeded := x, false
			for ; end < w && prob[y*w+end] > detHyst; end++ {
				seeded = seeded || mask[y*w+end]
			}
			if seeded {
				for ; x < end; x++ {
					mask[y*w+x] = true
				}
			}
			x = end
		}
	}
	const s = float64(outStride)
	var lines []rawLine
	for _, c := range cv.Components4(mask, w, h) {
		cnt := len(c.Pixels)
		if cnt < 3 {
			continue
		}
		slices.Sort(c.Pixels)
		px := make([]float64, cnt)
		cy := make([]float64, cnt)
		hh := make([]float32, cnt)
		var score float64
		for i, p := range c.Pixels {
			x, y := p%w, p/w
			hh[i] = float32(math.Exp(float64(out[2*n+p])))
			cy[i] = float64((float64(y)+0.5)*s) + float64(float32(out[n+p]*hh[i]))
			px[i] = (float64(x) + 0.5) * s
			score += float64(prob[p])
		}
		sorted := slices.Clone(hh)
		slices.Sort(sorted)
		height := percentile(sorted)
		x0, x1 := slices.Min(px), slices.Max(px)
		hf := float64(height)
		step := math.Max(outStride*2, 0.5*hf)
		nb := max(1, int(math.RoundToEven((x1-x0)/step)))
		den := float64(float32(math.Max(x1-x0, 1e-3)))
		xs := make([][]float64, nb)
		ys := make([][]float64, nb)
		for i := range px {
			b := min(int((px[i]-x0)/den*float64(nb)), nb-1)
			xs[b] = append(xs[b], px[i])
			ys[b] = append(ys[b], cy[i])
		}
		var pts [][2]float32
		for b := range nb {
			if len(xs[b]) > 0 {
				pts = append(pts, [2]float32{float32(median(xs[b])), float32(median(ys[b]))})
			}
		}
		if len(pts) >= 3 { // a median of three over the heights of the points
			y := make([]float32, len(pts))
			for i, p := range pts {
				y[i] = p[1]
			}
			for i := 1; i+1 < len(pts); i++ {
				a, b, c := y[i-1], y[i], y[i+1]
				pts[i][1] = max(min(a, b), min(max(a, b), c))
			}
		}
		ext := float64(endShrink*hf) + outStride/2.0
		centre := [][2]float32{{float32(x0 - ext), pts[0][1]}}
		centre = append(centre, pts...)
		centre = append(centre, [2]float32{float32(x1 + ext), pts[len(pts)-1][1]})
		lines = append(lines, rawLine{centre, height, float32(score / float64(cnt))})
	}
	if join {
		return joinLines(lines)
	}
	return lines
}

// joinLines appends to each line the nearest one that carries it on.
func joinLines(lines []rawLine) []rawLine {
	const gap, dy, dh = 1.0, 0.3, 0.35
	lines = slices.Clone(lines)
	sort.SliceStable(lines, func(i, j int) bool { return lines[i].centre[0][0] < lines[j].centre[0][0] })
	used := make([]bool, len(lines))
	hmax := make([]float64, len(lines)+1)
	for j := len(lines) - 1; j >= 0; j-- {
		hmax[j] = math.Max(hmax[j+1], float64(lines[j].h))
	}
	var out []rawLine
	for i := range lines {
		if used[i] {
			continue
		}
		used[i] = true
		cur := lines[i]
		for {
			end := cur.centre[len(cur.centre)-1]
			best, bestG := -1, float32(0)
			for j := i + 1; j < len(lines); j++ {
				start := lines[j].centre[0]
				if float64(start[0])-float64(end[0]) > gap*math.Max(float64(cur.h), hmax[j])*(1+1e-6)+1e-6 {
					break // this and every later line starts too far right
				}
				if used[j] {
					continue
				}
				h2 := lines[j].h
				g := start[0] - end[0]
				hm := float64(max(cur.h, h2))
				if float64(g) > gap*hm {
					continue
				}
				if float64(g) < -0.5*hm || math.Abs(float64(h2-cur.h)) > dh*hm || math.Abs(float64(start[1]-end[1])) > dy*hm {
					continue
				}
				if best < 0 || g < bestG {
					best, bestG = j, g
				}
			}
			if best < 0 {
				break
			}
			used[best] = true
			next := lines[best]
			w1 := end[0] - cur.centre[0][0]
			w2 := next.centre[len(next.centre)-1][0] - next.centre[0][0]
			den := max(w1+w2, 1e-3)
			cur = rawLine{
				centre: append(slices.Clone(cur.centre), next.centre...),
				h:      (float32(cur.h*w1) + float32(next.h*w2)) / den,
				score:  (float32(cur.score*w1) + float32(next.score*w2)) / den,
			}
		}
		out = append(out, cur)
	}
	return out
}

type detector struct{ m *onnx.Model }

// openDetector loads det.onnx from the model directory.
func openDetector(dir string) (*detector, error) {
	m, err := onnx.LoadFile(filepath.Join(dir, "det.onnx"))
	if err != nil {
		return nil, err
	}
	return &detector{m}, nil
}

// resizeGray resizes as page_to_input does: by area when shrinking, else
// linearly, both as OpenCV.
func resizeGray(g *image.Gray, w, h int, scale float64) cv.Image {
	src := cv.Image{W: g.Rect.Dx(), H: g.Rect.Dy(), Ch: 1, Pix: g.Pix}
	if w == src.W && h == src.H {
		return src
	}
	if scale < 1 {
		return cv.ResizeArea(src, w, h)
	}
	return cv.ResizeLinearOpenCV(src, w, h)
}

// at reads the image with its long side scaled to long.
func (d *detector) at(g *image.Gray, long int) ([]rawLine, float64, error) {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	scale := float64(long) / float64(max(h, w))
	nh := max(1, int(math.RoundToEven(float64(h)*scale)))
	nw := max(1, int(math.RoundToEven(float64(w)*scale)))
	src := resizeGray(g, nw, nh, scale)
	ph := (nh + inputMultiple - 1) / inputMultiple * inputMultiple
	pw := (nw + inputMultiple - 1) / inputMultiple * inputMultiple
	x := make([]float32, ph*pw)
	for y := range nh {
		for i := range nw {
			x[y*pw+i] = 1 - float32(src.Pix[y*nw+i])/255
		}
	}
	res, err := d.m.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, 1, 1, ph, pw)})
	if err != nil {
		return nil, 0, err
	}
	out := res[d.m.Outputs[0].Name]
	return decode(out.AsFloat(), out.Shape[2], out.Shape[3], true), scale, nil
}

type found struct {
	lines []rawLine
	scale float64
	// the pass at the page's own scale, kept for its large type
	base      []rawLine
	baseScale float64
}

// find reads an image that is frac of the page by long side, at the scale
// the whole page would be read at, or larger when the lines there are small.
func (d *detector) find(g *image.Gray, frac float64) (found, error) {
	side := func(long int) int { return max(inputMultiple, int(math.RoundToEven(float64(long)*frac))) }
	lines, s, err := d.at(g, side(detLong))
	if err != nil {
		return found{}, err
	}
	f := found{lines, s, lines, s}
	if len(lines) >= 8 {
		hs := make([]float64, len(lines))
		for i, l := range lines {
			hs[i] = float64(l.h)
		}
		if med := median(hs); med < smallH {
			ls := int(math.Min(detLongMax, detLong*targetH/math.Max(med, 1))) / inputMultiple * inputMultiple
			if ls > detLong {
				if f.lines, f.scale, err = d.at(g, side(ls)); err != nil {
					return found{}, err
				}
			}
		}
	}
	return f, nil
}

func lineBox(c [][2]float32, h float64) [4]float32 {
	x0, y0, x1, y1 := c[0][0], c[0][1], c[0][0], c[0][1]
	for _, p := range c[1:] {
		x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[0]), max(y1, p[1])
	}
	half := float32(h / 2)
	return [4]float32{x0, y0 - half, x1, y1 + half}
}

// pageLines maps raw lines to page pixels.
func pageLines(raw []rawLine, s float64, w, h int) []Line {
	fw, fh := float32(w), float32(h)
	var out []Line
	for _, r := range raw {
		c := make([][2]float32, len(r.centre))
		for i, p := range r.centre {
			c[i] = [2]float32{min(max(p[0]/float32(s), 0), fw), p[1] / float32(s)}
		}
		height := float64(r.h) / s
		b := lineBox(c, height)
		b = [4]float32{min(max(b[0], 0), fw), min(max(b[1], 0), fh), min(max(b[2], 0), fw), min(max(b[3], 0), fh)}
		if b[2]-b[0] < 2 || b[3]-b[1] < 2 {
			continue
		}
		out = append(out, Line{c, height, float64(r.score), b})
	}
	return out
}

func area(b [4]float32) float64 { return float64(float32((b[2] - b[0]) * (b[3] - b[1]))) }

func intersection(a, b [4]float32) (w, h float32) {
	return min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
}

// overlaps reports whether two boxes share 0.3 of the smaller.
func overlaps(a, b [4]float32) bool {
	iw, ih := intersection(a, b)
	return iw > 0 && ih > 0 && float64(float32(iw*ih)) >= 0.3*math.Max(math.Min(area(a), area(b)), 1)
}

// detect finds a page's lines.
func (d *detector) detect(g *image.Gray) ([]Line, error) {
	g = tight(g)
	w, h := g.Rect.Dx(), g.Rect.Dy()
	f, err := d.find(g, 1)
	if err != nil {
		return nil, err
	}
	out := pageLines(f.lines, f.scale, w, h)
	if f.scale > f.baseScale*1.01 { // large type breaks up at the larger scale
		var big []Line
		for _, l := range pageLines(f.base, f.baseScale, w, h) {
			if l.H*f.baseScale >= bigH {
				big = append(big, l)
			}
		}
		if len(big) > 0 {
			out = slices.DeleteFunc(out, func(l Line) bool {
				return slices.ContainsFunc(big, func(b Line) bool { return overlaps(l.Box, b.Box) })
			})
			out = append(out, big...)
		}
	}
	return d.extra(g, out, f.baseScale)
}

// free reports whether a box lies where no line has been found.
func free(b [4]float32, boxes [][4]float32) bool {
	ab := math.Max(area(b), 1)
	for _, e := range boxes {
		iw, ih := intersection(b, e)
		if iw > 0 && ih > 0 && float64(float32(iw*ih)) >= 0.3*math.Min(ab, math.Max(area(e), 1)) {
			return false
		}
	}
	return true
}

func boxesOf(a, b []Line) (out [][4]float32) {
	for _, l := range a {
		out = append(out, l.Box)
	}
	for _, l := range b {
		out = append(out, l.Box)
	}
	return
}

// every8th is the page at every eighth pixel each way.
func every8th(g *image.Gray) ([]byte, int, int) {
	w, h := (g.Rect.Dx()+7)/8, (g.Rect.Dy()+7)/8
	out := make([]byte, 0, w*h)
	for y := 0; y < g.Rect.Dy(); y += 8 {
		for x := 0; x < g.Rect.Dx(); x += 8 {
			out = append(out, g.Pix[y*g.Stride+x])
		}
	}
	return out, w, h
}

// unexplainedInk reports dark ink that no line covers: a title too big for
// the page-scale pass, or a picture.
func unexplainedInk(g *image.Gray, lines []Line) bool {
	sm, w, h := every8th(g)
	if len(sm) == 0 {
		return false
	}
	var hist [256]int
	for _, v := range sm {
		hist[v]++
	}
	thr := min(160, histMedian(&hist, len(sm))-60)
	if thr <= 0 {
		return false
	}
	covered := make([]bool, len(sm))
	for _, l := range lines {
		x0, y0 := max(0, int(l.Box[0]/8)), max(0, int(l.Box[1]/8))
		x1, y1 := min(w, int(l.Box[2]/8)+1), min(h, int(l.Box[3]/8)+1)
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				covered[y*w+x] = true
			}
		}
	}
	ink, un := 0, 0
	for i, v := range sm {
		if int(v) < thr {
			ink++
			if !covered[i] {
				un++
			}
		}
	}
	return ink > 0 && float64(un) >= 0.005*float64(len(sm)) && float64(un) >= 0.25*float64(ink)
}

// histMedian is int(np.median) of n values counted in hist.
func histMedian(hist *[256]int, n int) int {
	lo, hi, c := -1, -1, 0
	for v := range 256 {
		c += hist[v]
		if lo < 0 && c >= (n-1)/2+1 {
			lo = v
		}
		if hi < 0 && c >= n/2+1 {
			hi = v
			break
		}
	}
	return (lo + hi) / 2
}

// ground is the median grey of a box.
func ground(g *image.Gray, b [4]float32) float64 {
	x0, y0, x1, y1 := int(b[0]), int(b[1]), int(b[2]), int(b[3])
	x0, y0 = max(0, x0), max(0, y0)
	x1, y1 = min(max(x0+1, x1), g.Rect.Dx()), min(max(y0+1, y1), g.Rect.Dy())
	var hist [256]int
	n := 0
	for y := y0; y < y1; y++ {
		for _, v := range g.Pix[y*g.Stride+x0 : y*g.Stride+max(x0, x1)] {
			hist[v]++
			n++
		}
	}
	if n == 0 {
		return 255
	}
	lo, hi, c := -1, -1, 0
	for v := range 256 {
		c += hist[v]
		if lo < 0 && c >= (n-1)/2+1 {
			lo = v
		}
		if hi < 0 && c >= n/2+1 {
			hi = v
			break
		}
	}
	return float64(lo+hi) / 2
}

// extra adds lines the page-scale pass misses: very large type, and light
// type on a dark ground.
func (d *detector) extra(g *image.Gray, base []Line, s float64) ([]Line, error) {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	var add []Line
	if len(base) < bigMaxLines && unexplainedInk(g, base) {
		raw, s2, err := d.at(g, max(inputMultiple, detLong/2))
		if err != nil {
			return nil, err
		}
		for _, l := range pageLines(raw, s2, w, h) {
			if l.H*s < bigH {
				continue
			}
			// much shorter lines under it are its fragments
			base = slices.DeleteFunc(base, func(b Line) bool { return overlaps(b.Box, l.Box) && b.H < 0.6*l.H })
			if free(l.Box, boxesOf(base, add)) {
				add = append(add, l)
			}
		}
	}
	small, _, _ := every8th(g)
	dark := 0
	for _, v := range small {
		if v < 110 {
			dark++
		}
	}
	if len(small) > 0 && float64(dark)/float64(len(small)) >= darkShare {
		inv := image.NewGray(g.Rect)
		for i, v := range g.Pix {
			inv.Pix[i] = 255 - v
		}
		f, err := d.find(inv, 1)
		if err != nil {
			return nil, err
		}
		var light []Line
		for _, l := range pageLines(f.lines, f.scale, w, h) {
			if ground(g, l.Box) < 128 {
				light = append(light, l)
			}
		}
		if len(light) > 0 {
			// a line on dark ground under a light one is the ground's texture
			base = slices.DeleteFunc(base, func(b Line) bool {
				return ground(g, b.Box) < 128 && slices.ContainsFunc(light, func(l Line) bool { return overlaps(b.Box, l.Box) })
			})
			boxes := boxesOf(base, add)
			for _, l := range light {
				if free(l.Box, boxes) {
					add = append(add, l)
					boxes = append(boxes, l.Box)
				}
			}
		}
	}
	return append(base, add...), nil
}

// tight is the image with its rows packed and its origin at zero.
func tight(g *image.Gray) *image.Gray {
	if g.Rect.Min == (image.Point{}) && g.Stride == g.Rect.Dx() {
		return g
	}
	out := image.NewGray(image.Rect(0, 0, g.Rect.Dx(), g.Rect.Dy()))
	for y := range out.Rect.Dy() {
		copy(out.Pix[y*out.Stride:][:out.Stride], g.Pix[y*g.Stride:])
	}
	return out
}
