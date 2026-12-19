package ocr

import (
	"math"
	"sort"
)

// segmentWords splits a text-line crop into word spans [x0, x1) at gaps in
// the ink, for recognisers that read one word at a time (most CRNNs). The
// background is the crop's median brightness, so light-on-dark text works.
func segmentWords(c *RGB) [][2]int {
	if c.W < 2 || c.H < 2 {
		return [][2]int{{0, c.W}}
	}
	ink := columnInk(c)
	if ink == nil {
		return [][2]int{{0, c.W}}
	}
	// Collect the runs of ink and the gaps between them, then tell letter
	// gaps from word gaps: word gaps form a clearly wider cluster.
	var runs [][2]int
	start := -1
	for x := 0; x <= c.W; x++ {
		on := x < c.W && ink[x]
		if on && start < 0 {
			start = x
		} else if !on && start >= 0 {
			runs = append(runs, [2]int{start, x})
			start = -1
		}
	}
	if len(runs) == 0 {
		return [][2]int{{0, c.W}}
	}
	gaps := make([]int, len(runs)-1)
	for i := range gaps {
		gaps[i] = runs[i+1][0] - runs[i][1]
	}
	split := wordGap(gaps, c.H)
	var spans [][2]int
	cur := runs[0]
	for i, g := range gaps {
		if g >= split {
			spans = append(spans, cur)
			cur = runs[i+1]
		} else {
			cur[1] = runs[i+1][1]
		}
	}
	spans = append(spans, cur)
	// pad each word a little, without overlapping its neighbours
	m := max(1, c.H/6)
	for i := range spans {
		lo, hi := spans[i][0]-m, spans[i][1]+m
		if i > 0 {
			lo = max(lo, (spans[i-1][1]+spans[i][0])/2)
		}
		if i+1 < len(spans) {
			hi = min(hi, (spans[i][1]+spans[i+1][0])/2)
		}
		spans[i] = [2]int{max(0, lo), min(c.W, hi)}
	}
	return spans
}

// cropX returns columns [x0, x1) of the raster.
func (m *RGB) cropX(x0, x1 int) *RGB {
	w := x1 - x0
	out := &RGB{W: w, H: m.H, Pix: make([]uint8, w*m.H*3)}
	for y := 0; y < m.H; y++ {
		copy(out.Pix[y*w*3:(y+1)*w*3], m.Pix[(y*m.W+x0)*3:(y*m.W+x1)*3])
	}
	return out
}

// padRight widens the raster to w, filling with its border colour.
func (m *RGB) padRight(w int) *RGB {
	if w <= m.W {
		return m
	}
	// background: mean of the left and right border columns
	var sum [3]int
	n := 0
	for y := 0; y < m.H; y++ {
		for _, x := range []int{0, m.W - 1} {
			p := (y*m.W + x) * 3
			for c := 0; c < 3; c++ {
				sum[c] += int(m.Pix[p+c])
			}
			n++
		}
	}
	var bg [3]uint8
	for c := range bg {
		bg[c] = uint8(sum[c] / max(1, n))
	}
	out := &RGB{W: w, H: m.H, Pix: make([]uint8, w*m.H*3)}
	for y := 0; y < m.H; y++ {
		copy(out.Pix[y*w*3:], m.Pix[y*m.W*3:(y+1)*m.W*3])
		for x := m.W; x < w; x++ {
			copy(out.Pix[(y*w+x)*3:(y*w+x)*3+3], bg[:])
		}
	}
	return out
}

// wordGap picks the smallest gap width that separates words: the sorted
// gap widths jump where letter spacing ends and word spacing starts (in a
// monospace font, letter gaps around "i" or "l" are wide, so the largest
// relative jump is a better cut than a fixed width). Gaps under a fifth of
// the line height never separate; without a clear jump, half the height does.
func wordGap(gaps []int, h int) int {
	never, always := max(2, h/5), max(3, h/2)
	g := append([]int(nil), gaps...)
	sort.Ints(g)
	best, bestRatio := always, 1.3
	for k := 1; k < len(g); k++ {
		if g[k] < never {
			continue
		}
		if r := float64(g[k]) / math.Max(1, float64(g[k-1])); r > bestRatio {
			best, bestRatio = g[k], r
		}
	}
	return best
}

// splitLong cuts a word wider than maxRatio×height into pieces at the
// letter gaps nearest their middle, so fixed-width models need not squeeze
// it; the pieces are read without spaces between them.
func splitLong(c *RGB, x0, x1 int, maxRatio float64) [][2]int {
	if float64(x1-x0) <= maxRatio*float64(c.H) || x1-x0 < 8 {
		return [][2]int{{x0, x1}}
	}
	ink := columnInk(c)
	mid := (x0 + x1) / 2
	cut, bestD := mid, x1-x0
	for x := x0 + (x1-x0)/4; x < x1-(x1-x0)/4; x++ {
		if !ink[x] {
			if d := abs(x - mid); d < bestD {
				cut, bestD = x, d
			}
		}
	}
	return append(splitLong(c, x0, cut, maxRatio), splitLong(c, cut, x1, maxRatio)...)
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// columnInk reports, per column, whether it holds any ink (pixels far from
// the median background); nil when the crop has no contrast.
func columnInk(c *RGB) []bool {
	gray := make([]uint8, c.W*c.H)
	hist := make([]int, 256)
	for i := range gray {
		p := c.Pix[i*3:]
		v := uint8((299*int(p[0]) + 587*int(p[1]) + 114*int(p[2])) / 1000)
		gray[i] = v
		hist[v]++
	}
	// background: median; ink: far enough from it
	bg, acc := 0, 0
	for v, n := range hist {
		acc += n
		if acc*2 >= len(gray) {
			bg = v
			break
		}
	}
	vals := append([]uint8(nil), gray...)
	sort.Slice(vals, func(i, j int) bool { return vals[i] < vals[j] })
	lo, hi := int(vals[len(vals)/50]), int(vals[len(vals)-1-len(vals)/50])
	contrast := max(hi-bg, bg-lo)
	if contrast < 24 {
		return nil
	}
	thr := contrast / 5
	ink := make([]bool, c.W)
	for x := 0; x < c.W; x++ {
		n := 0
		for y := 0; y < c.H; y++ {
			d := int(gray[y*c.W+x]) - bg
			if d < 0 {
				d = -d
			}
			if d > thr {
				n++
			}
		}
		ink[x] = n > 0
	}
	return ink
}
