package myna

import (
	"fmt"
	"image"
	"math"
	"slices"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// Ruling lines, found from pixels as OpenCV's operations find them.
const (
	ruleMinH     = 3.0  // a horizontal rule is at least this many line heights long
	ruleMinV     = 1.6  // and a vertical one this many
	ruleMinFrac  = 0.02 // and at least this share of the page's side
	ruleThin     = 0.35 // thicker than this, in line heights, is a band
	ruleBand     = 4.0  // a band is this many times longer than thick
	ruleMaxSide  = 2000
	ruleMaxRules = 300
	blurSize     = 31
)

// bitmap is a mask of zeros and ones.
type bitmap struct {
	w, h int
	pix  []uint8
}

// reflect101 mirrors an index past an edge without repeating the edge.
func reflect101(i, n int) int {
	if n == 1 {
		return 0
	}
	for i < 0 || i >= n {
		if i < 0 {
			i = -i
		} else {
			i = 2*n - 2 - i
		}
	}
	return i
}

// boxBlur is the mean of each pixel's 31 x 31 neighbourhood.
func boxBlur(p []byte, w, h int) []byte {
	const r = blurSize / 2
	rows := make([]int, w*h)
	for y := range h {
		line := p[y*w : (y+1)*w]
		sum := 0
		for x := -r; x <= r; x++ {
			sum += int(line[reflect101(x, w)])
		}
		for x := range w {
			rows[y*w+x] = sum
			sum += int(line[reflect101(x+r+1, w)]) - int(line[reflect101(x-r, w)])
		}
	}
	out := make([]byte, w*h)
	sum := make([]int, w)
	for y := -r; y <= r; y++ {
		at := reflect101(y, h) * w
		for x := range w {
			sum[x] += rows[at+x]
		}
	}
	for y := range h {
		in, gone := reflect101(y+r+1, h)*w, reflect101(y-r, h)*w
		for x := range w {
			out[y*w+x] = byte(cv.Round(float64(sum[x]) * (1.0 / (blurSize * blurSize))))
			sum[x] += rows[in+x] - rows[gone+x]
		}
	}
	return out
}

func otsu(p []byte) float64 {
	var hist [256]int
	for _, v := range p {
		hist[v]++
	}
	scale := 1 / float64(len(p))
	mu := 0.0
	for i, n := range hist {
		mu += float64(i) * float64(n)
	}
	mu *= scale
	const eps = 1.1920928955078125e-07
	var mu1, q1, best, at float64
	for i, n := range hist {
		pi := float64(n) * scale
		mu1 *= q1
		q1 += pi
		q2 := 1 - q1
		if min(q1, q2) < eps || max(q1, q2) > 1-eps {
			continue
		}
		mu1 = (mu1 + float64(i)*pi) / q1
		mu2 := (mu - q1*mu1) / q2
		if s := q1 * q2 * (mu1 - mu2) * (mu1 - mu2); s > best {
			best, at = s, float64(i)
		}
	}
	return at
}

// darkPixels marks what is dark against its neighbourhood or dark overall.
func darkPixels(p []byte, w, h int) bitmap {
	bg := boxBlur(p, w, h)
	t := min(otsu(p), 160)
	out := bitmap{w, h, make([]uint8, w*h)}
	for i, v := range p {
		if min(int(v)+20, 255) < int(bg[i]) || float64(v) < t {
			out.pix[i] = 1
		}
	}
	return out
}

// sweep erodes (all) or dilates (any) along rows with a flat kernel of n,
// anchored at n/2; pixels outside the image do not count. across swaps axes.
func (b bitmap) sweep(n int, erode, across bool) bitmap {
	out := bitmap{b.w, b.h, make([]uint8, len(b.pix))}
	lines, length, step, next := b.h, b.w, 1, b.w
	if across {
		lines, length, step, next = b.w, b.h, b.w, 1
	}
	a := n / 2
	sum := make([]int, length+1)
	for l := range lines {
		base := l * next
		for i := range length {
			sum[i+1] = sum[i] + int(b.pix[base+i*step])
		}
		for i := range length {
			lo, hi := max(i-a, 0), min(i-a+n, length)
			on := sum[max(hi, lo)] - sum[lo]
			if erode && on == hi-lo || !erode && on > 0 {
				out.pix[base+i*step] = 1
			}
		}
	}
	return out
}

// pieces are the boxes of a mask's connected parts after joining pieces up to
// a pixel apart across the rule.
func (b bitmap) pieces(horizontal bool) [][4]int {
	return b.sweep(3, false, horizontal).boxes()
}

// boxes are the boxes of a mask's 8-connected parts.
func (d bitmap) boxes() [][4]int {
	seen := make([]bool, len(d.pix))
	var out [][4]int
	var stack []int
	for start, v := range d.pix {
		if v == 0 || seen[start] {
			continue
		}
		seen[start] = true
		stack = append(stack[:0], start)
		r := [4]int{d.w, d.h, 0, 0}
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			x, y := p%d.w, p/d.w
			r = [4]int{min(r[0], x), min(r[1], y), max(r[2], x+1), max(r[3], y+1)}
			for yy := max(y-1, 0); yy <= min(y+1, d.h-1); yy++ {
				for xx := max(x-1, 0); xx <= min(x+1, d.w-1); xx++ {
					if q := yy*d.w + xx; d.pix[q] != 0 && !seen[q] {
						seen[q] = true
						stack = append(stack, q)
					}
				}
			}
		}
		out = append(out, r)
	}
	return out
}

// findRules returns the page's horizontal and vertical rules; unit is the
// median text height, and strokes inside the text boxes are left out.
func findRules(g *image.Gray, unit float64, text [][4]float32) (hr, vr [][4]float32) {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	s := min(1.0, float64(ruleMaxSide)/float64(max(h, w)))
	img := cv.Image{W: w, H: h, Ch: 1, Pix: g.Pix}
	if s < 1 {
		img = cv.ResizeArea(img, max(1, int(float64(w)*s)), max(1, int(float64(h)*s)))
	}
	b := darkPixels(img.Pix, img.W, img.H)
	u := max(unit*s, 4)
	lh := int(max(ruleMinH*u, ruleMinFrac*float64(img.W)))
	lv := int(max(ruleMinV*u, ruleMinFrac*float64(img.H)))
	thin := ruleThin * u
	add := func(to *[][4]float32, x0, y0, x1, y1 int) {
		f := func(v int) float32 { return float32(float64(float32(v)) / s) }
		*to = append(*to, [4]float32{f(x0), f(y0), f(x1), f(y1)})
	}
	for _, p := range b.sweep(lh, true, false).sweep(lh, false, false).pieces(true) {
		x0, y0, x1, y1 := p[0], p[1], p[2], p[3]
		switch {
		case x1-x0 < lh:
		case float64(y1-y0) <= thin:
			add(&hr, x0, y0, x1, y1)
		case float64(x1-x0) >= max(ruleBand*float64(y1-y0), 2*float64(lh)):
			add(&hr, x0, y0, x1, y0+1)
			add(&hr, x0, y1-1, x1, y1)
		}
	}
	for _, p := range b.sweep(lv, true, true).sweep(lv, false, true).pieces(false) {
		x0, y0, x1, y1 := p[0], p[1], p[2], p[3]
		switch {
		case y1-y0 < lv:
		case float64(x1-x0) <= thin:
			add(&vr, x0, y0, x1, y1)
		case float64(y1-y0) >= max(ruleBand*float64(x1-x0), 2*float64(lv)):
			add(&vr, x0, y0, x0+1, y1)
			add(&vr, x1-1, y0, x1, y1)
		}
	}
	longest := func(r [][4]float32, axis int) [][4]float32 {
		if len(r) > ruleMaxRules {
			slices.SortStableFunc(r, func(a, b [4]float32) int {
				x, y := a[2+axis]-a[axis], b[2+axis]-b[axis]
				switch {
				case x > y:
					return -1
				case x < y:
					return 1
				}
				return 0
			})
			r = r[:ruleMaxRules]
		}
		return r
	}
	hr, vr = longest(hr, 0), longest(vr, 1)
	hr = slices.DeleteFunc(hr, func(q [4]float32) bool {
		yc := (q[1] + q[3]) / 2
		return slices.ContainsFunc(text, func(t [4]float32) bool {
			tall := t[3] - t[1]
			ov := min(q[2], t[2]) - max(q[0], t[0])
			return yc > t[1]+0.1*tall && yc < t[3]-0.1*tall && ov > 0.8*(q[2]-q[0])
		})
	})
	vr = slices.DeleteFunc(vr, func(q [4]float32) bool {
		xc := (q[0] + q[2]) / 2
		return slices.ContainsFunc(text, func(t [4]float32) bool {
			ov := min(q[3], t[3]) - max(q[1], t[1])
			return ov > 0.8*(q[3]-q[1]) && xc > t[0]+1 && xc < t[2]-1
		})
	})
	return hr, vr
}

func sprintBox(b [4]float32) string {
	return fmt.Sprintf("%.0f,%.0f,%.0f,%.0f", math.Round(float64(b[0])), math.Round(float64(b[1])), math.Round(float64(b[2])), math.Round(float64(b[3])))
}
