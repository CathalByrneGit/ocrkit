package pleias

// rec.py's LazyLineNet and _vendor/hw_crop.py's crop_line: the lines of a
// handwritten page, and each line cut along its own curve. (readers.go has
// the simpler R version, used without the page engine.)

import (
	"errors"
	"math"
	"slices"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// handLine is one LineNet line: its centre curve, extent and pitch, in page
// pixels.
type handLine struct {
	xs, ys            []float64
	x0, x1, pitch, ym float64
}

// linePage is detect_and_crop: each line's box in reading order and, by box
// index, its prepared crop. Fewer than two lines give nothing.
func (e *Engine) linePage(g *gray) ([]ocr.Rect, map[int]*gray, error) {
	k := 1600 / float64(max(g.H, g.W))
	s := resizeBy(g, k, k < 1)
	p := percentileU8(s.Pix, 80, 0.5)
	bg, ink := p[0], p[1]
	ph, pw := (s.H+31)/32*32, (s.W+31)/32*32
	x := onnx.NewFloat(1, 1, ph, pw)
	for y := 0; y < s.H; y++ {
		for i := 0; i < s.W; i++ {
			v := (bg - float64(s.at(i, y))) / math.Max(30, bg-ink)
			x.F[y*pw+i] = float32(math.Max(0, math.Min(1, v)))
		}
	}
	out, err := e.run("linenet", x)
	if err != nil {
		return nil, nil, err
	}
	core := out[0]
	if len(core.Shape) != 4 {
		return nil, nil, errors.New("pleias linenet: unexpected output shape")
	}
	h, w := core.Shape[2], core.Shape[3]
	lines := orderLines(decodeLines(core.F[:h*w], w, h, k), float64(g.W), 0)
	if len(lines) < 2 {
		return nil, nil, nil
	}
	W, H := float64(g.W), float64(g.H)
	var boxes []ocr.Rect
	crops := map[int]*gray{}
	for _, d := range lines {
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, y := range d.curve(d.x0, d.x1) {
			lo, hi = math.Min(lo, y[1]), math.Max(hi, y[1])
		}
		b := ocr.Rect{X0: math.Max(0, d.x0), Y0: math.Max(0, lo-0.6*d.pitch), X1: math.Min(W, d.x1), Y1: math.Min(H, hi+0.55*d.pitch)}
		if b.X1-b.X0 < 4 || b.Y1-b.Y0 < 4 {
			continue
		}
		if c := cropHandLine(g, d); c != nil && c.W >= 8 {
			crops[len(boxes)] = handPrep(c)
		}
		boxes = append(boxes, b)
	}
	return boxes, crops, nil
}

// curve samples the centre line at 24 points from a to b.
func (d handLine) curve(a, b float64) [24][2]float64 {
	var out [24][2]float64
	for i := range out {
		x := a + (b-a)*float64(i)/23
		if i == 23 {
			x = b
		}
		out[i] = [2]float64{x, interp(d.xs, d.ys, x)}
	}
	return out
}

// decodeLines is _decode: one line per connected core of the half-size map
// (logit above 0 is a probability above 0.5).
func decodeLines(logits []float32, w, h int, k float64) []handLine {
	const core, shrink = 0.22, 0.15
	bin := make([]uint8, w*h)
	for i, v := range logits {
		if v > 0 {
			bin[i] = 1
		}
	}
	n, lab, stats := components(bin, w, h)
	f := 2 / k
	var out []handLine
	for i := 1; i < n; i++ {
		x, y, cw, ch, area := stats[i][0], stats[i][1], stats[i][2], stats[i][3], stats[i][4]
		if cw < 6 || area < 12 {
			continue
		}
		cols, sy := make([]int, cw), make([]float64, cw)
		for yy := 0; yy < ch; yy++ {
			for xx := 0; xx < cw; xx++ {
				if lab[(y+yy)*w+x+xx] == int32(i) {
					cols[xx]++
					sy[xx] += float64(yy)
				}
			}
		}
		var filled []int
		for _, c := range cols {
			if c > 0 {
				filled = append(filled, c)
			}
		}
		slices.Sort(filled)
		thick := float64(filled[(len(filled)-1)/2]+filled[len(filled)/2]) / 2
		pitch := math.Max(2, thick/(2*core))
		step := max(1, int(pitch/2))
		var bx, by []float64
		for a := 0; a < cw; a += step {
			c, sum := 0, 0.0
			for j := a; j < min(a+step, cw); j++ {
				c += cols[j]
				sum += sy[j]
			}
			if c > 0 {
				bx = append(bx, float64(x+a)+float64(step)/2)
				by = append(by, float64(y)+sum/float64(c))
			}
		}
		if len(bx) == 1 {
			bx, by = []float64{float64(x), float64(x + cw)}, []float64{by[0], by[0]}
		}
		d := handLine{x0: (float64(x) - shrink*pitch) * f, x1: (float64(x+cw) + shrink*pitch) * f, pitch: pitch * f}
		sum := 0.0
		for j := range bx {
			d.xs, d.ys = append(d.xs, bx[j]*f), append(d.ys, by[j]*f)
			sum += by[j]
		}
		d.ym = sum / float64(len(by)) * f
		out = append(out, d)
	}
	return out
}

// orderLines is _order: top to bottom, after splitting into columns where a
// vertical gutter crosses (almost) no line.
func orderLines(lines []handLine, W float64, depth int) []handLine {
	down := func(ls []handLine) []handLine {
		out := slices.Clone(ls)
		sort.SliceStable(out, func(a, b int) bool { return out[a].ym < out[b].ym })
		return out
	}
	if len(lines) < 6 || depth > 2 {
		return down(lines)
	}
	a, b := math.Inf(1), math.Inf(-1)
	for _, l := range lines {
		a, b = math.Min(a, l.x0), math.Max(b, l.x1)
	}
	bestCross, bestOff, gutter := -1, 0.0, 0.0
	lo, hi := a+0.2*(b-a), a+0.8*(b-a)
	for i := range 121 {
		g := lo + (hi-lo)*float64(i)/120
		if i == 120 {
			g = hi
		}
		cross, left := 0, 0
		for _, l := range lines {
			if l.x0+0.02*(b-a) < g && g < l.x1-0.02*(b-a) {
				cross++
			}
			if (l.x0+l.x1)/2 < g {
				left++
			}
		}
		off := math.Abs(g - (a+b)/2)
		if left >= 3 && len(lines)-left >= 3 && (bestCross < 0 || cross < bestCross || cross == bestCross && off < bestOff) {
			bestCross, bestOff, gutter = cross, off, g
		}
	}
	if bestCross < 0 || float64(bestCross) > math.Max(1, 0.05*float64(len(lines))) {
		return down(lines)
	}
	var left, right []handLine
	for _, l := range lines {
		if (l.x0+l.x1)/2 < gutter {
			left = append(left, l)
		} else {
			right = append(right, l)
		}
	}
	return append(orderLines(left, W, depth+1), orderLines(right, W, depth+1)...)
}

// cropHandLine cuts the band around a line's curve and paints what lies
// outside the band in the paper's gray.
func cropHandLine(g *gray, d handLine) *gray {
	W, H := float64(g.W), float64(g.H)
	p := d.pitch
	x0, x1 := float64(int(d.x0)), math.Ceil(d.x1)
	samples := d.curve(math.Max(0, x0-0.5*p), math.Min(W, x1+0.5*p))
	var poly []ocr.Point
	for _, s := range samples {
		poly = append(poly, ocr.Point{X: s[0], Y: s[1] - 0.6*p})
	}
	for i := len(samples) - 1; i >= 0; i-- {
		poly = append(poly, ocr.Point{X: samples[i][0], Y: samples[i][1] + 0.55*p})
	}
	lo, hi := math.Inf(1), math.Inf(-1)
	for _, q := range poly {
		lo, hi = math.Min(lo, q.Y), math.Max(hi, q.Y)
	}
	Y0, Y1 := max(0, int(lo)), min(int(H), int(hi)+1)
	X0, X1 := max(0, int(math.Max(0, x0-0.5*p))), min(int(W), int(math.Min(W, x1+0.5*p)))
	if X1-X0 < 4 || Y1-Y0 < 4 {
		return nil
	}
	c := newGray(X1-X0, Y1-Y0)
	for y := 0; y < c.H; y++ {
		copy(c.Pix[y*c.W:(y+1)*c.W], g.Pix[(Y0+y)*g.W+X0:])
	}
	for i := range poly {
		poly[i].X -= float64(X0)
		poly[i].Y -= float64(Y0)
	}
	mask := polygonMask(poly, c.W, c.H)
	var outside []uint8
	for i, m := range mask {
		if m == 0 {
			outside = append(outside, c.Pix[i])
		}
	}
	var paper uint8
	if len(outside) > 50 {
		paper = uint8(percentileU8(outside, 50)[0])
	} else {
		paper = uint8(percentileU8(c.Pix, 80)[0])
	}
	for i, m := range mask {
		if m == 0 {
			c.Pix[i] = paper
		}
	}
	return c
}
