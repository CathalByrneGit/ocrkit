package cv

import "math"

// Plane is a single-channel float32 image.
type Plane struct {
	W, H int
	Pix  []float32
}

// NewPlane is a black plane.
func NewPlane(w, h int) Plane { return Plane{W: w, H: h, Pix: make([]float32, w*h)} }

type floatTap struct {
	src int
	f   float32
}

func floatTaps(src, dst int, area, clampWeights bool) []floatTap {
	inv := float64(dst) / float64(src)
	scale := 1 / inv
	out := make([]floatTap, dst)
	for d := range out {
		var sx int
		var f float32
		if area {
			sx = int(math.Floor(float64(d) * scale))
			f = float32(float64(d+1) - float64(sx+1)*inv)
			if f <= 0 {
				f = 0
			} else {
				f -= float32(math.Floor(float64(f)))
			}
		} else {
			fx := float32((float64(d)+0.5)*scale - 0.5)
			fl := float32(math.Floor(float64(fx)))
			sx, f = int(fl), fx-fl
		}
		if clampWeights {
			if sx < 0 {
				sx, f = 0, 0
			}
			if sx >= src-1 {
				sx, f = src-1, 0
			}
		}
		out[d] = floatTap{sx, f}
	}
	return out
}

func linearPlane(p Plane, w, h int, area bool) Plane {
	xt, yt := floatTaps(p.W, w, area, true), floatTaps(p.H, h, area, area)
	rows := make([][]float32, p.H)
	row := func(y int) []float32 {
		y = min(max(y, 0), p.H-1)
		if rows[y] == nil {
			r := make([]float32, w)
			line := p.Pix[y*p.W:]
			for dx, t := range xt {
				if t.src+1 < p.W {
					r[dx] = float32(line[t.src]*(1-t.f)) + float32(line[t.src+1]*t.f)
				} else {
					r[dx] = line[t.src]
				}
			}
			rows[y] = r
		}
		return rows[y]
	}
	out := NewPlane(w, h)
	for dy, t := range yt {
		r0, r1 := row(t.src), row(t.src+1)
		o := out.Pix[dy*w:]
		for i := range w {
			o[i] = float32(r0[i]*(1-t.f)) + float32(r1[i]*t.f)
		}
	}
	return out
}

// ResizeLinearPlane is OpenCV's INTER_LINEAR on float32.
func ResizeLinearPlane(p Plane, w, h int) Plane {
	if w == p.W && h == p.H {
		return p
	}
	return linearPlane(p, w, h, false)
}

// ResizeAreaPlane is OpenCV's INTER_AREA on float32.
func ResizeAreaPlane(p Plane, w, h int) Plane {
	if w == p.W && h == p.H {
		return p
	}
	sx, sy := float64(p.W)/float64(w), float64(p.H)/float64(h)
	if sx < 1 || sy < 1 {
		return linearPlane(p, w, h, true)
	}
	out := NewPlane(w, h)
	if kx, ky := int(math.Round(sx)), int(math.Round(sy)); math.Abs(sx-float64(kx)) < 0x1p-52 && math.Abs(sy-float64(ky)) < 0x1p-52 {
		scale := 1 / float32(kx*ky)
		for dy := range h {
			for dx := range w {
				var s float32
				for yy := range ky {
					for xx := range kx {
						s += p.Pix[(dy*ky+yy)*p.W+dx*kx+xx]
					}
				}
				out.Pix[dy*w+dx] = s * scale
			}
		}
		return out
	}
	xt, yt := areaTab(p.W, w, sx), areaTab(p.H, h, sy)
	buf, have := make([]float32, w), -1
	for dy, taps := range yt {
		o := out.Pix[dy*w : (dy+1)*w]
		for _, t := range taps {
			if have != t.src {
				line := p.Pix[t.src*p.W:]
				for dx, xs := range xt {
					var s float32
					for _, a := range xs {
						s += float32(line[a.src] * a.alpha)
					}
					buf[dx] = s
				}
				have = t.src
			}
			for i, v := range buf {
				o[i] += float32(v * t.alpha)
			}
		}
	}
	return out
}
