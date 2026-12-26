package pleias

// The OpenCV and Pillow operations the handwriting and maths paths need
// beyond cv.go.

import (
	"math"
	"slices"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// resizeCubic is cv2.resize with INTER_CUBIC as the x86 builds of OpenCV do
// it (through IPP): the kernel with a = -0.75, summed in floating point. A
// build without IPP can differ by one gray level.
func resizeCubic(g *gray, w, h int) *gray {
	axis := func(n, src int) ([]int, [][4]float64) {
		ofs, cs := make([]int, n), make([][4]float64, n)
		scale := float64(src) / float64(n)
		for i := range ofs {
			f := float32((float64(i)+0.5)*scale - 0.5)
			s := int(math.Floor(float64(f)))
			const a = float32(-0.75)
			x := f - float32(s)
			c0 := ((a*(x+1)-5*a)*(x+1)+8*a)*(x+1) - 4*a
			c1 := ((a+2)*x-(a+3))*x*x + 1
			c2 := ((a+2)*(1-x)-(a+3))*(1-x)*(1-x) + 1
			ofs[i], cs[i] = s, [4]float64{float64(c0), float64(c1), float64(c2), float64(1 - c0 - c1 - c2)}
		}
		return ofs, cs
	}
	xofs, alpha := axis(w, g.W)
	yofs, beta := axis(h, g.H)
	clip := func(v, n int) int { return min(max(v, 0), n-1) }
	rows := make([]float64, w*g.H)
	for y := 0; y < g.H; y++ {
		S := g.Pix[y*g.W : (y+1)*g.W]
		for x := 0; x < w; x++ {
			v := 0.0
			for k, c := range alpha[x] {
				v += float64(S[clip(xofs[x]+k-1, g.W)]) * c
			}
			rows[y*w+x] = v
		}
	}
	out := newGray(w, h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := 0.0
			for k, c := range beta[y] {
				v += rows[clip(yofs[y]+k-1, g.H)*w+x] * c
			}
			out.Pix[y*w+x] = sat8(roundEven(v))
		}
	}
	return out
}

// warpWhite is warp with cv2's BORDER_CONSTANT white instead of replicated
// edges.
func warpWhite(g *gray, m [9]float64, w, h int) *gray {
	inv := invert3(m)
	out := newGray(w, h)
	px := func(x, y int) float32 {
		if x < 0 || y < 0 || x >= g.W || y >= g.H {
			return 255
		}
		return float32(g.Pix[y*g.W+x])
	}
	for y := 0; y < h; y++ {
		Y := float64(y)
		for x := 0; x < w; x++ {
			X := float64(x)
			ww := inv[6]*X + inv[7]*Y + inv[8]
			sx := float32((inv[0]*X + inv[1]*Y + inv[2]) / ww)
			sy := float32((inv[3]*X + inv[4]*Y + inv[5]) / ww)
			ix, iy := int(math.Floor(float64(sx))), int(math.Floor(float64(sy)))
			ax, ay := sx-float32(ix), sy-float32(iy)
			p00, p01, p10, p11 := px(ix, iy), px(ix+1, iy), px(ix, iy+1), px(ix+1, iy+1)
			v0 := fma32(ax, p01-p00, p00)
			v1 := fma32(ax, p11-p10, p10)
			out.Pix[y*w+x] = sat8(roundEven(float64(fma32(ay, v1-v0, v0))))
		}
	}
	return out
}

// polygonMask is Pillow's ImageDraw.polygon(pts, fill) as a 0/1 canvas of
// w x h: a port of ImagingDrawPolygon and polygon_generic (Draw.c, Pillow
// 13), which truncate the vertices to integers.
func polygonMask(pts []ocr.Point, w, h int) []uint8 {
	mask := make([]uint8, w*h)
	type edge struct {
		x0, y0, xmin, ymin, xmax, ymax int
		dx                             float32
	}
	add := func(x0, y0, x1, y1 int) edge {
		e := edge{x0: x0, y0: y0, xmin: min(x0, x1), ymin: min(y0, y1), xmax: max(x0, x1), ymax: max(y0, y1)}
		if y0 != y1 {
			e.dx = float32(x1-x0) / float32(y1-y0)
		}
		return e
	}
	if len(pts) < 2 {
		return mask
	}
	xy := make([][2]int, len(pts))
	for i, p := range pts {
		xy[i] = [2]int{int(p.X), int(p.Y)}
	}
	var all []edge
	for i := 0; i < len(xy)-1; i++ {
		x0, y0, x1, y1 := xy[i][0], xy[i][1], xy[i+1][0], xy[i+1][1]
		// a horizontal line that carries straight on from another
		if y0 == y1 && i != 0 && y0 == xy[i-1][1] {
			last := &all[len(all)-1]
			if x1 > x0 && x0 > xy[i-1][0] {
				last.xmax = x1
				continue
			}
			if x1 < x0 && x0 < xy[i-1][0] {
				last.xmin = x1
				continue
			}
		}
		all = append(all, add(x0, y0, x1, y1))
	}
	if end := xy[len(xy)-1]; end != xy[0] {
		all = append(all, add(end[0], end[1], xy[0][0], xy[0][1]))
	}
	hline := func(x0, y, x1 int) {
		if y < 0 || y >= h {
			return
		}
		for x := max(0, x0); x <= min(w-1, x1); x++ {
			mask[y*w+x] = 1
		}
	}
	ymin, ymax := h-1, 0
	var table []edge
	for _, e := range all {
		ymin, ymax = min(ymin, e.ymin), max(ymax, e.ymax)
		if e.ymin == e.ymax {
			hline(e.xmin, e.ymin, e.xmax)
			continue
		}
		table = append(table, e)
	}
	ymin, ymax = max(ymin, 0), min(ymax, h)
	at := func(e edge, y int) float32 { return float32(float32(y-e.y0)*e.dx) + float32(e.x0) }
	round := func(f float32) float32 { return float32(math.Round(float64(f))) }
	up := func(f float32) int {
		if f >= 0 {
			return int(math.Floor(float64(f + 0.5)))
		}
		return -int(math.Floor(math.Abs(float64(f)) + 0.5))
	}
	down := func(f float32) int {
		if f >= 0 {
			return int(math.Ceil(float64(f - 0.5)))
		}
		return -int(math.Ceil(math.Abs(float64(f)) - 0.5))
	}
	var xx []float32
	for y := ymin; y <= ymax; y++ {
		xx = xx[:0]
		for i, cur := range table {
			if y < cur.ymin || y > cur.ymax {
				continue
			}
			xx = append(xx, at(cur, y))
			last := len(xx) - 1
			switch {
			case y == cur.ymax && y < ymax:
				xx = append(xx, xx[last]) // drawn consistently
			case (y == cur.ymin || y == cur.ymax) && cur.dx != 0:
				// join corners that would otherwise be apart
				for _, other := range table[:i] {
					if y != other.ymin && y != other.ymax || other.dx == 0 || round(xx[last]) != round(at(other, y)) {
						continue
					}
					next := y + 1
					if y == cur.ymax {
						next = y - 1
					}
					if next < other.ymin || next > other.ymax {
						continue
					}
					a, b := at(cur, next), at(other, next)
					if xx[last] > a+1 && xx[last] > b+1 {
						xx[last] = round(max(a, b)) + 1
					} else if xx[last] < a-1 && xx[last] < b-1 {
						xx[last] = round(min(a, b)) - 1
					}
					break
				}
			}
		}
		slices.Sort(xx)
		for i := 1; i < len(xx); i += 2 {
			hline(up(xx[i-1]), y, down(xx[i]))
		}
	}
	return mask
}
