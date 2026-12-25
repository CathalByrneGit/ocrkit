package myna

import (
	"image"
	"math"
	"slices"
	"strings"

	onnx "github.com/CathalByrneGit/goonnx"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// Turning a scan upright: a few degrees of skew by the sharpness of its ink
// rows, then quarter turns by what reads best.
const (
	skewMin    = 0.8  // degrees: a smaller tilt is left
	skewGain   = 1.15 // the rows must get this much sharper
	skewSide   = 1200
	skewPoints = 100_000

	probeLines = 16
	probeWidth = 384
	probeSure  = 0.9 // a page read this well as it is stays
	turnMin    = 0.6
	turnMargin = 0.2
	turnFar    = 0.4 // reading this much better, a quarter turn needs no longer lines
	longLines  = 6.0 // upright lines this long rule out a quarter turn
	netSure    = 0.5
	netDown    = 0.8
	netUp      = 0.2
	netMargin  = 0.15
)

// sharpness scores how much the ink gathers into rows at a tilt.
func sharpness(ys, xs []float64, degrees float64, hist []int) float64 {
	t := degrees * math.Pi / 180
	c, s := math.Cos(t), math.Sin(t)
	rows := make([]int, len(ys))
	least := math.MaxInt
	for i := range ys {
		rows[i] = int(float64(ys[i]*c) - float64(xs[i]*s))
		least = min(least, rows[i])
	}
	clear(hist)
	for _, r := range rows {
		hist[r-least]++
	}
	sum := 0.0
	for _, n := range hist {
		sum += float64(n) * float64(n)
	}
	return sum
}

// rotation is OpenCV's getRotationMatrix2D: degrees counter-clockwise about
// (cx, cy).
func rotation(cx, cy, degrees float64) [6]float64 {
	t := degrees * math.Pi / 180
	a, b := math.Cos(t), math.Sin(t)
	return [6]float64{a, b, (1-a)*cx - b*cy, -b, a, b*cx + (1-a)*cy}
}

// rotate turns a page about its centre, repeating its edge pixels, sampling as
// OpenCV's warpAffine does: source positions in 1/32 pixels.
func rotate(g *image.Gray, degrees float64) *image.Gray {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	m := rotation(float64(w)/2, float64(h)/2, degrees)
	det := 1 / (m[0]*m[4] - m[1]*m[3])
	a11, a12, a21, a22 := m[4]*det, -m[1]*det, -m[3]*det, m[0]*det
	b1, b2 := -a11*m[2]-a12*m[5], -a21*m[2]-a22*m[5]
	out := image.NewGray(image.Rect(0, 0, w, h))
	at := func(x, y int) int {
		return int(g.Pix[min(max(y, 0), h-1)*g.Stride+min(max(x, 0), w-1)])
	}
	fixed := func(v float64) int { return int(math.RoundToEven(v * 1024)) }
	for y := range h {
		x0 := fixed(float64(a12*float64(y)) + b1)
		y0 := fixed(float64(a22*float64(y)) + b2)
		for x := range w {
			sx := (x0 + fixed(a11*float64(x)) + 16) >> 5
			sy := (y0 + fixed(a21*float64(x)) + 16) >> 5
			ix, iy, fx, fy := sx>>5, sy>>5, sx&31, sy&31
			v := at(ix, iy)*(32-fx)*(32-fy) + at(ix+1, iy)*fx*(32-fy) +
				at(ix, iy+1)*(32-fx)*fy + at(ix+1, iy+1)*fx*fy
			out.Pix[y*out.Stride+x] = byte((v*32 + 1<<14) >> 15)
		}
	}
	return out
}

// deskew straightens a page turned a few degrees and returns the angle it
// turned it by, or 0 when the page is left.
func deskew(g *image.Gray) (*image.Gray, float64) {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	img := cv.Image{W: w, H: h, Ch: 1, Pix: g.Pix}
	if f := min(1.0, float64(skewSide)/float64(max(h, w))); f < 1 {
		tw, th := max(1, int(float64(w)*f)), max(1, int(float64(h)*f))
		if s := float64(ruleMaxSide) / float64(max(h, w)); s < 1 {
			img = cv.ResizeArea(img, max(1, int(float64(w)*s)), max(1, int(float64(h)*s)))
		}
		if img.W != tw || img.H != th {
			img = cv.ResizeArea(img, tw, th)
		}
	}
	t := otsu(img.Pix)
	var ys, xs []float64
	for i, v := range img.Pix {
		if float64(v) <= t {
			ys, xs = append(ys, float64(i/img.W)), append(xs, float64(i%img.W))
		}
	}
	n := len(ys)
	if n < 2000 || float64(n) > 0.4*float64(len(img.Pix)) {
		return g, 0
	}
	if n > skewPoints { // an even sample of the ink
		for i := range skewPoints {
			ys[i], xs[i] = ys[i*n/skewPoints], xs[i*n/skewPoints]
		}
		ys, xs = ys[:skewPoints], xs[:skewPoints]
	}
	hist := make([]int, img.H*2+img.W)
	best := func(from, step float64, count int) (angle, score float64) {
		score = -1
		for i := range count {
			a := from + float64(i)*step
			if s := sharpness(ys, xs, a, hist); s > score {
				angle, score = a, s
			}
		}
		return angle, score
	}
	straight := sharpness(ys, xs, 0, hist)
	coarse, _ := best(-5, 0.25, 41)
	// numpy's arange: the step is the difference of its first two values
	from := coarse - 0.25
	a, score := best(from, (from+0.05)-from, int(math.Ceil((coarse+0.251-from)/0.05)))
	if math.Abs(a) < skewMin || score < skewGain*straight {
		return g, 0
	}
	return rotate(g, a), a
}

// quarter turns a page k quarter turns counter-clockwise.
func quarter(g *image.Gray, k int) *image.Gray {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	switch k % 4 {
	case 1:
		out := image.NewGray(image.Rect(0, 0, h, w))
		for y := range w {
			for x := range h {
				out.Pix[y*out.Stride+x] = g.Pix[x*g.Stride+w-1-y]
			}
		}
		return out
	case 2:
		out := image.NewGray(image.Rect(0, 0, w, h))
		for y := range h {
			for x := range w {
				out.Pix[y*out.Stride+x] = g.Pix[(h-1-y)*g.Stride+w-1-x]
			}
		}
		return out
	case 3:
		out := image.NewGray(image.Rect(0, 0, h, w))
		for y := range w {
			for x := range h {
				out.Pix[y*out.Stride+x] = g.Pix[(h-1-x)*g.Stride+y]
			}
		}
		return out
	}
	return g
}

// probe cuts the starts of up to probeLines of the wider lines.
func (e *Engine) probe(g *image.Gray, found []Line) []cv.Plane {
	lines := slices.Clone(found)
	width := func(l Line) float32 { return l.Box[2] - l.Box[0] }
	slices.SortStableFunc(lines, func(a, b Line) int { return cmpFloat(width(b), width(a)) })
	if len(lines) > probeLines {
		lines = lines[len(lines)/10:] // the widest tenth: streaks and rules
		half := lines[:min(len(lines), max(probeLines, len(lines)/2))]
		var spread []Line
		for i := range probeLines {
			spread = append(spread, half[cv.Round(float64(i)*(float64(len(half)-1)/float64(probeLines-1)))])
		}
		lines = spread
	}
	out := make([]cv.Plane, len(lines))
	for i, l := range lines {
		centre, tall := e.geometry(l.Centre, l.H)
		crop := cropLine(g, centre, tall).crop
		w := min(crop.W, probeWidth)
		p := cv.NewPlane(w, crop.H)
		for y := range crop.H {
			copy(p.Pix[y*w:(y+1)*w], crop.Pix[y*crop.W:])
		}
		out[i] = p
	}
	return out
}

// geometry is a detector line in the frame the Latin recogniser was trained on.
func (e *Engine) geometry(centre [][2]float32, h float64) ([][2]float32, float64) {
	if e.scale == 1 && e.shift == 0 {
		return centre, h
	}
	tall := h * e.scale
	out := slices.Clone(centre)
	for i := range out {
		out[i][1] += float32(e.shift * tall)
	}
	return out, tall
}

// confidence is the recogniser's mean confidence over crops, longer readings
// counting for more.
func (e *Engine) confidence(crops []cv.Plane) (float64, error) {
	in := make([]strips, len(crops))
	for i, c := range crops {
		hi := func() cv.Plane {
			return cv.ResizeLinearPlane(c, max(8, cv.Round(float64(c.W*hiHeight)/float64(c.H))), hiHeight)
		}
		in[i] = strips{crop: c, hi: hi, tall: hi}
	}
	got, err := e.lines.rec.read(in)
	if err != nil {
		return 0, err
	}
	sum, total := 0.0, 0.0
	for _, r := range got.out {
		w := float64(max(len([]rune(strings.TrimSpace(r.text))), 1))
		sum += r.conf * w
		total += w
	}
	return sum / total, nil
}

func halfTurn(crops []cv.Plane) []cv.Plane {
	out := make([]cv.Plane, len(crops))
	for i, c := range crops {
		p := cv.NewPlane(c.W, c.H)
		for k, v := range c.Pix {
			p.Pix[len(c.Pix)-1-k] = v
		}
		out[i] = p
	}
	return out
}

// sample reads a page's probe as it is and, unless that reaches sure, turned
// half a turn (-1 when skipped).
func (e *Engine) sample(g *image.Gray, found []Line, sure float64) (up, down float64, err error) {
	if len(found) == 0 {
		return 0, 0, nil
	}
	crops := e.probe(g, found)
	if up, err = e.confidence(crops); err != nil || up >= sure {
		return up, -1, err
	}
	down, err = e.confidence(halfTurn(crops))
	return up, down, err
}

// netSample is the orientation network's probability that the page is upright
// and that it is upside down.
func (e *Engine) netSample(g *image.Gray, found []Line) (up, down float64, err error) {
	if len(found) == 0 {
		return 0, 0, nil
	}
	crops := e.probe(g, found)
	widest := 0
	for _, c := range crops {
		widest = max(widest, c.W)
	}
	W := max(8, (widest+7)/8*8)
	x := make([]float32, len(crops)*cropHeight*W)
	widths := make([]int64, len(crops))
	for i, c := range crops {
		widths[i] = int64(c.W)
		for y := range cropHeight {
			copy(x[(i*cropHeight+y)*W:], c.Pix[y*c.W:(y+1)*c.W])
		}
	}
	res, err := e.onet.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, len(crops), 1, cropHeight, W), "widths": onnx.FromInts(widths, len(crops))})
	if err != nil {
		return 0, 0, err
	}
	total := 0.0
	for i, p := range softmaxRows(res[e.onet.Outputs[0].Name].AsFloat(), len(crops)) {
		w := float64(crops[i].W)
		up += p[0] * w
		down += p[2] * w
		total += w
	}
	return up / total, down / total, nil
}

// lineLength is the lines' median length in their own heights.
func lineLength(found []Line) float64 {
	var v []float64
	for _, l := range found {
		v = append(v, float64(l.Box[2]-l.Box[0])/max(l.H, 1))
	}
	if len(v) == 0 {
		return 0
	}
	return median(v)
}

// orient is how many quarter turns counter-clockwise bring a page upright.
func (e *Engine) orient(g *image.Gray) (int, error) {
	found, err := e.lines.det.detect(g)
	if err != nil {
		return 0, err
	}
	up, down, err := e.netSample(g, found)
	if err != nil || up >= netSure {
		return 0, err
	}
	c0, c2, err := e.sample(g, found, probeSure)
	if err != nil || c0 >= probeSure {
		return 0, err
	}
	conf := [4]float64{c0, 0, c2, 0}
	length, turnedLength := lineLength(found), 0.0
	if length < longLines {
		side := quarter(g, 1)
		other, err := e.lines.det.detect(side)
		if err != nil {
			return 0, err
		}
		turnedLength = lineLength(other)
		if conf[1], conf[3], err = e.sample(side, other, 2); err != nil {
			return 0, err
		}
	}
	best := 0
	for _, k := range []int{2, 1, 3} { // the order ties go in
		if conf[k] > conf[best] {
			best = k
		}
	}
	if best != 0 && (conf[best] < turnMin || conf[best]-c0 < turnMargin) {
		if !(best == 2 && down >= netDown && up <= netUp && conf[2] >= turnMin && conf[2]-c0 >= netMargin) {
			best = 0
		}
	}
	if best%2 == 1 && turnedLength <= length && !(conf[best] >= 0.85 && conf[best]-c0 >= turnFar) {
		best = 0
	}
	return best, nil
}
