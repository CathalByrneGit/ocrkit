package myna

import (
	"image"
	"math"
)

// inkMap says which pixels differ from the page's background: dark text on a
// light page, or light text on a dark one.
type inkMap struct {
	g    *image.Gray
	dark bool
	t    int
}

func newInk(g *image.Gray) inkMap {
	var hist [256]int
	for _, v := range g.Pix {
		hist[v]++
	}
	bg := histMedian(&hist, len(g.Pix))
	if bg >= 128 {
		return inkMap{g, true, min(160, bg-40)}
	}
	return inkMap{g, false, max(95, bg+40)}
}

// columns marks the columns of [x0, x1) with ink in rows [y0, y1).
func (m inkMap) columns(x0, y0, x1, y1 int) []bool {
	out := make([]bool, max(x1-x0, 0))
	for y := y0; y < y1; y++ {
		row := m.g.Pix[y*m.g.Stride:]
		for x := x0; x < x1; x++ {
			if v := int(row[x]); m.dark && v < m.t || !m.dark && v > m.t {
				out[x-x0] = true
			}
		}
	}
	return out
}

// blankRuns marks the columns in blank runs at least minW wide.
func blankRuns(inked []bool, minW int) []bool {
	out := make([]bool, len(inked))
	for i := 0; i < len(inked); {
		if inked[i] {
			i++
			continue
		}
		j := i
		for j < len(inked) && !inked[j] {
			j++
		}
		if j-i >= minW {
			for ; i < j; i++ {
				out[i] = true
			}
		}
		i = j
	}
	return out
}

func anyTrue(v []bool, from, to int) bool {
	for i := max(from, 0); i < min(to, len(v)); i++ {
		if v[i] {
			return true
		}
	}
	return false
}

func countTrue(v []bool) (n int) {
	for _, b := range v {
		if b {
			n++
		}
	}
	return
}

// yAt interpolates the centre line at x, as np.interp does.
func yAt(c [][2]float32, x float64) float64 {
	if x <= float64(c[0][0]) {
		return float64(c[0][1])
	}
	for i := 1; i < len(c); i++ {
		x0, x1 := float64(c[i-1][0]), float64(c[i][0])
		if x <= x1 && x1 > x0 {
			y0, y1 := float64(c[i-1][1]), float64(c[i][1])
			return y0 + (x-x0)*(y1-y0)/(x1-x0)
		}
	}
	return float64(c[len(c)-1][1])
}

// cut is the part of a line between x = a and x = b.
func cut(l Line, a, b float64) Line {
	c := [][2]float32{{float32(a), float32(yAt(l.Centre, a))}}
	for _, p := range l.Centre {
		if x := float64(p[0]); a < x && x < b {
			c = append(c, p)
		}
	}
	c = append(c, [2]float32{float32(b), float32(yAt(l.Centre, b))})
	return Line{c, l.H, l.Score, [4]float32{float32(a), l.Box[1], float32(b), l.Box[3]}}
}

// centreY is the median height of a line's centre.
func centreY(l Line) float64 {
	ys := make([]float64, len(l.Centre))
	for i, p := range l.Centre {
		ys[i] = float64(p[1])
	}
	return median(ys)
}

func level(l Line) bool {
	return math.Abs(float64(l.Centre[len(l.Centre)-1][1]-l.Centre[0][1])) < 0.5*l.H
}

// pieces cuts a line at the given spans, keeping those long enough with ink;
// a line is never lost.
func pieces(l Line, spans [][2]float64, minLen float64, inked []bool, x0 int) []Line {
	var out []Line
	for _, s := range spans {
		if s[1]-s[0] >= minLen && anyTrue(inked, int(s[0])-x0, int(s[1])-x0) {
			out = append(out, cut(l, s[0], s[1]))
		}
	}
	if len(out) == 0 {
		return []Line{l}
	}
	return out
}

// lineInk is a level line's extent and the columns inked along its middle.
func lineInk(m inkMap, l Line) (x0, x1 int, inked []bool) {
	w, h := m.g.Rect.Dx(), m.g.Rect.Dy()
	x0, x1 = int(max(0, l.Box[0])), int(min(float32(w), l.Box[2]))
	cy := centreY(l)
	y0 := min(int(math.Max(0, cy-0.35*l.H)), h)
	y1 := int(math.Min(float64(h), cy+0.35*l.H+1))
	return x0, x1, m.columns(x0, y0, x1, y1)
}

const (
	gutterGap     = 0.5
	gutterShare   = 0.8
	gutterLines   = 6
	gutterMinLine = 12.0
	gutterMinCol  = 6.0
	gutterMaxW    = 0.2
)

// splitGutters cuts lines the detector joined across a column gutter: an x
// range blank in most of the lines over it.
func splitGutters(g *image.Gray, lines []Line) []Line {
	if len(lines) < gutterLines {
		return lines
	}
	g = tight(g)
	w := g.Rect.Dx()
	ink := newInk(g)
	span := make([]int, w)
	gap := make([]int, w)
	type mask struct {
		x0, x1     int
		blank, ink []bool
	}
	masks := make([]*mask, len(lines))
	for i, l := range lines {
		x0, x1 := int(max(0, l.Box[0])), int(min(float32(w), l.Box[2]))
		if !level(l) || float64(x1-x0) < gutterMinLine*l.H {
			continue
		}
		_, _, inked := lineInk(ink, l)
		if float64(countTrue(inked)) < 2*l.H { // unusual contrast: never cut
			continue
		}
		blank := blankRuns(inked, max(2, int(gutterGap*l.H)))
		masks[i] = &mask{x0, x1, blank, inked}
		for x := x0; x < x1; x++ {
			span[x]++
			if blank[x-x0] {
				gap[x]++
			}
		}
	}
	gutter := make([]bool, w)
	for x := int(0.15 * float64(w)); x < int(0.85*float64(w)); x++ {
		gutter[x] = span[x] >= gutterLines && float64(gap[x]) >= gutterShare*float64(max(span[x], 1))
	}
	var runs [][2]int
	for i := 0; i < w; {
		if !gutter[i] {
			i++
			continue
		}
		j := i
		for j < w && gutter[j] {
			j++
		}
		if float64(j-i) <= gutterMaxW*float64(w) {
			runs = append(runs, [2]int{i, j})
		}
		i = j
	}
	if len(runs) == 0 {
		return lines
	}
	var out []Line
	for i, l := range lines {
		m := masks[i]
		if m == nil {
			out = append(out, l)
			continue
		}
		var spans [][2]float64
		a := float64(l.Box[0])
		for _, r := range runs {
			mid := (r[0] + r[1]) / 2
			side := gutterMinCol * l.H
			if !(float64(m.x0)+side < float64(mid) && float64(mid) < float64(m.x1)-side && m.blank[mid-m.x0] && float64(mid)-a >= side) {
				continue
			}
			// the blank run of this line around the gutter: cut at its edges
			left, right := mid-m.x0, mid-m.x0
			for left > 0 && m.blank[left-1] {
				left--
			}
			for right < len(m.blank)-1 && m.blank[right+1] {
				right++
			}
			spans = append(spans, [2]float64{a, float64(m.x0 + left)})
			a = float64(m.x0 + right + 1)
		}
		if len(spans) == 0 {
			out = append(out, l)
			continue
		}
		spans = append(spans, [2]float64{a, float64(l.Box[2])})
		out = append(out, pieces(l, spans, l.H, m.ink, m.x0)...)
	}
	return out
}

const (
	alignEdges = 3
	alignTol   = 1.0
	alignWin   = 20.0
)

// splitAligned cuts a long line at a blank gap where nearby lines end on the
// left and start on the right.
func splitAligned(g *image.Gray, lines []Line) []Line {
	if len(lines) < 2*alignEdges+1 {
		return lines
	}
	g = tight(g)
	w := g.Rect.Dx()
	ink := newInk(g)
	mid := func(l Line) float64 { return float64((l.Box[1] + l.Box[3]) / 2) }
	var out []Line
	for k, l := range lines {
		x0, x1 := int(max(0, l.Box[0])), int(min(float32(w), l.Box[2]))
		if float64(x1-x0) < gutterMinLine*l.H || !level(l) {
			out = append(out, l)
			continue
		}
		_, _, inked := lineInk(ink, l)
		if float64(countTrue(inked)) < 2*l.H {
			out = append(out, l)
			continue
		}
		blank := blankRuns(inked, max(2, int(gutterGap*l.H)))
		y := centreY(l)
		tol := alignTol * l.H
		var spans [][2]float64
		a := float64(l.Box[0])
		for i := 0; i < len(blank); {
			if !blank[i] {
				i++
				continue
			}
			j := i
			for j < len(blank) && blank[j] {
				j++
			}
			left, right := float64(x0+i), float64(x0+j)
			i = j
			ends, starts, cross := 0, 0, 0
			for n, o := range lines {
				if n == k || math.Abs(mid(o)-y) >= alignWin*l.H {
					continue
				}
				if float64(o.Box[0]) < left-tol && float64(o.Box[2]) > right+tol {
					cross++
				}
				if float64(o.Box[2]-o.Box[0]) >= 0.8*float64(x1-x0) {
					continue
				}
				if math.Abs(float64(o.Box[2])-left) < tol {
					ends++
				}
				if math.Abs(float64(o.Box[0])-right) < tol {
					starts++
				}
			}
			if ends >= alignEdges && starts >= alignEdges && cross < min(ends, starts) &&
				left-a >= gutterMinCol*l.H && float64(x1)-right >= gutterMinCol*l.H {
				spans = append(spans, [2]float64{a, left})
				a = right
			}
		}
		if len(spans) == 0 {
			out = append(out, l)
			continue
		}
		spans = append(spans, [2]float64{a, float64(l.Box[2])})
		out = append(out, pieces(l, spans, l.H, inked, x0)...)
	}
	return out
}

const (
	channelWindow   = 3.0
	channelGap      = 0.6
	channelSide     = 12.0
	channelMinLines = 200 // only dense pages: newspapers
)

// splitChannels cuts a long line where a blank vertical channel runs through
// it, on pages with at least minLines lines.
func splitChannels(g *image.Gray, lines []Line, minLines int) []Line {
	if len(lines) < max(4, minLines) {
		return lines
	}
	g = tight(g)
	w, h := g.Rect.Dx(), g.Rect.Dy()
	ink := newInk(g)
	var out []Line
	for _, l := range lines {
		x0, x1 := int(max(0, l.Box[0])), int(min(float32(w), l.Box[2]))
		if l.H < 4 || float64(x1-x0) < 2*channelSide*l.H {
			out = append(out, l)
			continue
		}
		y0 := int(math.Max(0, float64(l.Box[1])-channelWindow*l.H))
		y1 := int(math.Min(float64(h), float64(l.Box[3])+channelWindow*l.H))
		window := ink.columns(x0, y0, x1, y1)
		own := ink.columns(x0, int(max(0, l.Box[1])), x1, min(int(min(float32(h), l.Box[3]))+1, h))
		blank := blankRuns(window, max(2, int(channelGap*l.H)))
		var spans [][2]float64
		a := float64(l.Box[0])
		for i := 0; i < len(blank); {
			if !blank[i] {
				i++
				continue
			}
			j := i
			for j < len(blank) && blank[j] {
				j++
			}
			left, right := float64(x0+i), float64(x0+j)
			if left-a >= channelSide*l.H && float64(x1)-right >= channelSide*l.H && anyTrue(own, 0, i) && anyTrue(own, j, len(own)) {
				spans = append(spans, [2]float64{a, left})
				a = right
			}
			i = j
		}
		if len(spans) == 0 {
			out = append(out, l)
			continue
		}
		spans = append(spans, [2]float64{a, float64(l.Box[2])})
		out = append(out, pieces(l, spans, l.H, own, x0)...)
	}
	return out
}
