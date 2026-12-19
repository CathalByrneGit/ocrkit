package ocr

import (
	"math"
	"sort"
)

// Point is a 2-D point in image pixel coordinates.
type Point struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// Quad is a text box: top-left, top-right, bottom-right, bottom-left.
type Quad [4]Point

// Rect is an axis-aligned bounding rectangle.
type Rect struct {
	X0 float64 `json:"x0"`
	Y0 float64 `json:"y0"`
	X1 float64 `json:"x1"`
	Y1 float64 `json:"y1"`
}

func (r Rect) W() float64  { return r.X1 - r.X0 }
func (r Rect) H() float64  { return r.Y1 - r.Y0 }
func (r Rect) CY() float64 { return (r.Y0 + r.Y1) / 2 }
func (r Rect) CX() float64 { return (r.X0 + r.X1) / 2 }
func (r Rect) Union(o Rect) Rect {
	return Rect{math.Min(r.X0, o.X0), math.Min(r.Y0, o.Y0), math.Max(r.X1, o.X1), math.Max(r.Y1, o.Y1)}
}

// Bounds returns the axis-aligned bounding box of the quad.
func (q Quad) Bounds() Rect {
	r := Rect{q[0].X, q[0].Y, q[0].X, q[0].Y}
	for _, p := range q[1:] {
		r.X0, r.Y0 = math.Min(r.X0, p.X), math.Min(r.Y0, p.Y)
		r.X1, r.Y1 = math.Max(r.X1, p.X), math.Max(r.Y1, p.Y)
	}
	return r
}

func dist(a, b Point) float64 { return math.Hypot(a.X-b.X, a.Y-b.Y) }

func cross(o, a, b Point) float64 { return (a.X-o.X)*(b.Y-o.Y) - (a.Y-o.Y)*(b.X-o.X) }

// convexHull (Andrew's monotone chain). Returns counter-clockwise hull.
func convexHull(pts []Point) []Point {
	if len(pts) < 3 {
		return pts
	}
	sort.Slice(pts, func(i, j int) bool {
		if pts[i].X != pts[j].X {
			return pts[i].X < pts[j].X
		}
		return pts[i].Y < pts[j].Y
	})
	h := make([]Point, 0, 2*len(pts))
	for _, p := range pts {
		for len(h) >= 2 && cross(h[len(h)-2], h[len(h)-1], p) <= 0 {
			h = h[:len(h)-1]
		}
		h = append(h, p)
	}
	lower := len(h) + 1
	for i := len(pts) - 2; i >= 0; i-- {
		p := pts[i]
		for len(h) >= lower && cross(h[len(h)-2], h[len(h)-1], p) <= 0 {
			h = h[:len(h)-1]
		}
		h = append(h, p)
	}
	return h[:len(h)-1]
}

// rotRect is a rotated rectangle: centre, side lengths and unit axes.
type rotRect struct {
	c      Point
	w, h   float64
	ux, uy Point // unit vectors along w and h
}

func (r rotRect) corners() [4]Point {
	hw, hh := r.w/2, r.h/2
	mk := func(sx, sy float64) Point {
		return Point{r.c.X + sx*hw*r.ux.X + sy*hh*r.uy.X, r.c.Y + sx*hw*r.ux.Y + sy*hh*r.uy.Y}
	}
	return [4]Point{mk(-1, -1), mk(1, -1), mk(1, 1), mk(-1, 1)}
}

// minAreaRect computes the minimum-area enclosing rectangle using rotating
// calipers over the convex hull.
func minAreaRect(pts []Point) rotRect {
	hull := convexHull(append([]Point(nil), pts...))
	if len(hull) == 1 {
		return rotRect{c: hull[0], ux: Point{1, 0}, uy: Point{0, 1}}
	}
	best := rotRect{w: math.Inf(1), h: 1}
	bestArea := math.Inf(1)
	n := len(hull)
	for i := 0; i < n; i++ {
		a, b := hull[i], hull[(i+1)%n]
		l := dist(a, b)
		if l == 0 {
			continue
		}
		ux := Point{(b.X - a.X) / l, (b.Y - a.Y) / l}
		uy := Point{-ux.Y, ux.X}
		minU, maxU, minV, maxV := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
		for _, p := range hull {
			u := p.X*ux.X + p.Y*ux.Y
			v := p.X*uy.X + p.Y*uy.Y
			minU, maxU = math.Min(minU, u), math.Max(maxU, u)
			minV, maxV = math.Min(minV, v), math.Max(maxV, v)
		}
		area := (maxU - minU) * (maxV - minV)
		if area < bestArea {
			bestArea = area
			cu, cv := (minU+maxU)/2, (minV+maxV)/2
			best = rotRect{
				c:  Point{cu*ux.X + cv*uy.X, cu*ux.Y + cv*uy.Y},
				w:  maxU - minU,
				h:  maxV - minV,
				ux: ux, uy: uy,
			}
		}
	}
	return best
}

// orderQuad orders 4 points as tl, tr, br, bl (PaddleOCR get_mini_boxes logic).
func orderQuad(p [4]Point) Quad {
	s := p
	sort.Slice(s[:], func(i, j int) bool { return s[i].X < s[j].X })
	var tl, bl, tr, br Point
	if s[1].Y > s[0].Y {
		tl, bl = s[0], s[1]
	} else {
		tl, bl = s[1], s[0]
	}
	if s[3].Y > s[2].Y {
		tr, br = s[2], s[3]
	} else {
		tr, br = s[3], s[2]
	}
	return Quad{tl, tr, br, bl}
}

func pointInConvexQuad(q Quad, x, y float64) bool {
	p := Point{x, y}
	sign := 0
	for i := 0; i < 4; i++ {
		c := cross(q[i], q[(i+1)%4], p)
		s := 0
		if c > 0 {
			s = 1
		} else if c < 0 {
			s = -1
		}
		if s == 0 {
			continue
		}
		if sign == 0 {
			sign = s
		} else if s != sign {
			return false
		}
	}
	return true
}

// homography maps unit-square-like dst rect corners to src quad corners.
// Returns h such that src = H * [x y 1].
func homography(dst, src [4]Point) [9]float64 {
	// Solve 8x8 linear system A h = b.
	var A [8][9]float64
	for i := 0; i < 4; i++ {
		x, y := dst[i].X, dst[i].Y
		u, v := src[i].X, src[i].Y
		A[2*i] = [9]float64{x, y, 1, 0, 0, 0, -u * x, -u * y, u}
		A[2*i+1] = [9]float64{0, 0, 0, x, y, 1, -v * x, -v * y, v}
	}
	// Gaussian elimination with partial pivoting
	for c := 0; c < 8; c++ {
		piv := c
		for r := c + 1; r < 8; r++ {
			if math.Abs(A[r][c]) > math.Abs(A[piv][c]) {
				piv = r
			}
		}
		A[c], A[piv] = A[piv], A[c]
		if math.Abs(A[c][c]) < 1e-12 {
			continue
		}
		for r := 0; r < 8; r++ {
			if r == c {
				continue
			}
			f := A[r][c] / A[c][c]
			for k := c; k < 9; k++ {
				A[r][k] -= f * A[c][k]
			}
		}
	}
	var h [9]float64
	for i := 0; i < 8; i++ {
		if A[i][i] != 0 {
			h[i] = A[i][8] / A[i][i]
		}
	}
	h[8] = 1
	return h
}
