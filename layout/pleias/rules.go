package pleias

import "image"

// ruleMaps is layout.py's rule_maps: OpenCV's mean adaptive threshold
// (block 31, C 15, inverted) opened with a long horizontal and a long
// vertical rectangle, leaving ruling lines. Values are 0 or 1, row-major.
func ruleMaps(g *image.Gray) (hr, vr []uint8, w, h int) {
	b := g.Bounds()
	w, h = b.Dx(), b.Dy()
	bin := adaptiveThreshold(g, w, h)
	kh, kv := max(25, w/40), max(25, h/40)
	hr = openLine(bin, w, h, kh, 1, 0)
	vr = openLine(bin, w, h, kv, 0, 1)
	return hr, vr, w, h
}

func clampI(v, lo, hi int) int { return min(max(v, lo), hi) }

// adaptiveThreshold: 1 where a pixel is at least 15 darker than the mean
// of its 31x31 neighbourhood (borders replicated, mean rounded).
func adaptiveThreshold(g *image.Gray, w, h int) []uint8 {
	const r, area = 15, 31 * 31
	px := func(x, y int) int { return int(g.Pix[clampI(y, 0, h-1)*g.Stride+clampI(x, 0, w-1)]) }
	// horizontal sums with replicated borders, then vertical
	hs := make([]int, w*h)
	for y := 0; y < h; y++ {
		s := 0
		for x := -r; x <= r; x++ {
			s += px(x, y)
		}
		for x := 0; x < w; x++ {
			hs[y*w+x] = s
			s += px(x+r+1, y) - px(x-r, y)
		}
	}
	out := make([]uint8, w*h)
	for x := 0; x < w; x++ {
		col := func(y int) int { return hs[clampI(y, 0, h-1)*w+x] }
		s := 0
		for y := -r; y <= r; y++ {
			s += col(y)
		}
		for y := 0; y < h; y++ {
			mean := (s + area/2) / area
			if int(g.Pix[y*g.Stride+x])-mean <= -15 {
				out[y*w+x] = 1
			}
			s += col(y+r+1) - col(y-r)
		}
	}
	return out
}

// openLine erodes then dilates a 0/1 map with a k-long line along (dx,dy),
// as OpenCV does: the window is [p-k/2, p-k/2+k-1] for both, and pixels
// outside the image are ignored.
func openLine(src []uint8, w, h, k, dx, dy int) []uint8 {
	er := lineFilter(src, w, h, k, dx, dy, true)
	return lineFilter(er, w, h, k, dx, dy, false)
}

func lineFilter(src []uint8, w, h, k, dx, dy int, erode bool) []uint8 {
	out := make([]uint8, w*h)
	n, m := w, h // n along the line, m across
	if dy == 1 {
		n, m = h, w
	}
	at := func(i, j int) int { // i along, j across
		if dy == 1 {
			return i*w + j
		}
		return j*w + i
	}
	a := k / 2
	pre := make([]int, n+1)
	for j := 0; j < m; j++ {
		for i := 0; i < n; i++ {
			pre[i+1] = pre[i] + int(src[at(i, j)])
		}
		for i := 0; i < n; i++ {
			lo, hi := max(0, i-a), min(n-1, i-a+k-1)
			ones := pre[hi+1] - pre[lo]
			if (erode && ones == hi-lo+1) || (!erode && ones > 0) {
				out[at(i, j)] = 1
			}
		}
	}
	return out
}

// ruleFeats is layout.py's rule_feats: how much ruling there is just above,
// below, left and right of each line, at 0.8 and 2 line heights.
func ruleFeats(ls []pline, hr, vr []uint8, Wm, Hm int) [][]float32 {
	out := make([][]float32, len(ls))
	for n, l := range ls {
		x0, y0, x1, y1 := int(l.BBox.X0), int(l.BBox.Y0), int(l.BBox.X1), int(l.BBox.Y1)
		x0, x1 = max(0, min(Wm-1, x0)), max(1, min(Wm, x1))
		y0, y1 = max(0, min(Hm-1, y0)), max(1, min(Hm, y1))
		h := max(2, y1-y0)
		var f []float32
		for _, k := range []float64{0.8, 2.0} {
			d := int(k * float64(h))
			for _, ab := range [][2]int{{max(0, y0-d), y0}, {y1, min(Hm, y1+d)}} {
				f = append(f, colMaxMean(hr, Wm, ab[0], ab[1], x0, x1))
			}
			for _, ab := range [][2]int{{max(0, x0-d), x0}, {x1, min(Wm, x1+d)}} {
				f = append(f, rowMaxMean(vr, Wm, y0, y1, ab[0], ab[1]))
			}
		}
		out[n] = f
	}
	return out
}

// colMaxMean: m[y0:y1, x0:x1].max(axis=0).mean(), 0 when empty.
func colMaxMean(m []uint8, w, y0, y1, x0, x1 int) float32 {
	if y1 <= y0 || x1 <= x0 {
		return 0
	}
	s := 0
	for x := x0; x < x1; x++ {
		for y := y0; y < y1; y++ {
			if m[y*w+x] != 0 {
				s++
				break
			}
		}
	}
	return float32(float64(s) / float64(x1-x0))
}

// rowMaxMean: m[y0:y1, x0:x1].max(axis=1).mean(), 0 when empty.
func rowMaxMean(m []uint8, w, y0, y1, x0, x1 int) float32 {
	if y1 <= y0 || x1 <= x0 {
		return 0
	}
	s := 0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			if m[y*w+x] != 0 {
				s++
				break
			}
		}
	}
	return float32(float64(s) / float64(y1-y0))
}
