// Package cv holds the few OpenCV routines the ported readers need, with
// OpenCV's own fixed-point arithmetic.
package cv

import "math"

// Image is an interleaved 8-bit image of Ch channels.
type Image struct {
	W, H, Ch int
	Pix      []byte
}

// New is a black image.
func New(w, h, ch int) Image { return Image{W: w, H: h, Ch: ch, Pix: make([]byte, w*h*ch)} }

const resizeOne = 1 << 11

// Round is OpenCV's cvRound: to nearest, ties to even.
func Round(v float64) int { return int(math.RoundToEven(v)) }

// SatShort rounds to a 16-bit integer, saturating.
func SatShort(v float32) int32 {
	return int32(min(max(Round(float64(v)), math.MinInt16), math.MaxInt16))
}

type tap struct {
	src    int
	a0, a1 int32
}

func linearTaps(src, dst int, area bool) []tap {
	inv := float64(dst) / float64(src)
	scale := 1 / inv
	out := make([]tap, dst)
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
		if sx < 0 {
			sx, f = 0, 0
		}
		if sx >= src-1 {
			sx, f = src-1, 0
		}
		out[d] = tap{sx, SatShort((1 - f) * resizeOne), SatShort(f * resizeOne)}
	}
	return out
}

func resizeTaps(m Image, w, h int, area, shiftRows bool) Image {
	xt, yt := linearTaps(m.W, w, area), linearTaps(m.H, h, area)
	if shiftRows {
		yt = rowTaps(m.H, h)
	}
	ch := m.Ch
	rows := make([][]int32, m.H)
	row := func(y int) []int32 {
		if rows[y] != nil {
			return rows[y]
		}
		r := make([]int32, w*ch)
		line := m.Pix[y*m.W*ch:]
		for dx, t := range xt {
			for c := range ch {
				s0 := int32(line[t.src*ch+c])
				if t.src+1 < m.W {
					r[dx*ch+c] = s0*t.a0 + int32(line[(t.src+1)*ch+c])*t.a1
				} else {
					r[dx*ch+c] = s0 * resizeOne
				}
			}
		}
		rows[y] = r
		return r
	}
	out := New(w, h, ch)
	for dy, t := range yt {
		r0, r1 := row(min(max(t.src, 0), m.H-1)), row(min(max(t.src+1, 0), m.H-1))
		o := out.Pix[dy*w*ch:]
		for i := range w * ch {
			var v int64
			if shiftRows {
				v = int64(((t.a0*(r0[i]>>4))>>16 + (t.a1*(r1[i]>>4))>>16 + 2) >> 2)
			} else {
				v = (int64(r0[i])*int64(t.a0) + int64(r1[i])*int64(t.a1) + 1<<21) >> 22
			}
			o[i] = byte(min(max(v, 0), 255))
		}
	}
	return out
}

// ResizeLinear is OpenCV's INTER_LINEAR.
func ResizeLinear(m Image, w, h int) Image {
	if w == m.W && h == m.H {
		return m
	}
	return resizeTaps(m, w, h, false, false)
}

// rowTaps are the row weights of OpenCV's resize, which, unlike its column
// weights, are not cut off at the edges: both rows of a pair clamp to the
// same one there.
func rowTaps(src, dst int) []tap {
	scale := 1 / (float64(dst) / float64(src))
	out := make([]tap, dst)
	for d := range out {
		fy := float32((float64(d)+0.5)*scale - 0.5)
		fl := float32(math.Floor(float64(fy)))
		f := fy - fl
		out[d] = tap{int(fl), SatShort((1 - f) * resizeOne), SatShort(f * resizeOne)}
	}
	return out
}

type areaTap struct {
	src   int
	alpha float32
}

func areaTab(src, dst int, scale float64) [][]areaTap {
	out := make([][]areaTap, dst)
	for d := range out {
		f1 := float64(d) * scale
		f2 := f1 + scale
		cell := math.Min(scale, float64(src)-f1)
		s2 := min(int(math.Floor(f2)), src-1)
		s1 := min(int(math.Ceil(f1)), s2)
		var t []areaTap
		if float64(s1)-f1 > 1e-3 {
			t = append(t, areaTap{s1 - 1, float32((float64(s1) - f1) / cell)})
		}
		for s := s1; s < s2; s++ {
			t = append(t, areaTap{s, float32(1 / cell)})
		}
		if f2-float64(s2) > 1e-3 {
			t = append(t, areaTap{s2, float32(math.Min(math.Min(f2-float64(s2), 1), cell) / cell)})
		}
		out[d] = t
	}
	return out
}

// ResizeArea is OpenCV's INTER_AREA.
func ResizeArea(m Image, w, h int) Image {
	if w == m.W && h == m.H {
		return m
	}
	sx, sy := float64(m.W)/float64(w), float64(m.H)/float64(h)
	if sx < 1 || sy < 1 {
		return resizeTaps(m, w, h, true, false)
	}
	ch := m.Ch
	out := New(w, h, ch)
	if kx, ky := int(math.Round(sx)), int(math.Round(sy)); math.Abs(sx-float64(kx)) < 0x1p-52 && math.Abs(sy-float64(ky)) < 0x1p-52 {
		area := kx * ky
		for dy := range h {
			for dx := range w {
				for c := range ch {
					s := 0
					for yy := range ky {
						for xx := range kx {
							s += int(m.Pix[((dy*ky+yy)*m.W+dx*kx+xx)*ch+c])
						}
					}
					v := (s + 2) >> 2
					if area != 4 {
						v = Round(float64(s) * float64(1/float32(area)))
					}
					out.Pix[(dy*w+dx)*ch+c] = byte(min(v, 255))
				}
			}
		}
		return out
	}
	xt, yt := areaTab(m.W, w, sx), areaTab(m.H, h, sy)
	buf, sum, have := make([]float32, w*ch), make([]float32, w*ch), -1
	for dy, taps := range yt {
		clear(sum)
		for _, t := range taps {
			if have != t.src {
				clear(buf)
				line := m.Pix[t.src*m.W*ch:]
				for dx, xs := range xt {
					for _, a := range xs {
						for c := range ch {
							buf[dx*ch+c] += float32(float32(line[a.src*ch+c]) * a.alpha)
						}
					}
				}
				have = t.src
			}
			for i, v := range buf {
				sum[i] += float32(v * t.alpha)
			}
		}
		o := out.Pix[dy*w*ch:]
		for i, s := range sum {
			o[i] = byte(min(max(Round(float64(s)), 0), 255))
		}
	}
	return out
}

// Component is a connected region of a mask.
type Component struct {
	X0, Y0, X1, Y1 int
	Pixels         []int // y*w+x
}

// Components4 finds the 4-connected regions of a mask.
func Components4(mask []bool, w, h int) []Component {
	seen := make([]bool, w*h)
	var out []Component
	var stack []int
	for start := range w * h {
		if !mask[start] || seen[start] {
			continue
		}
		seen[start] = true
		stack = append(stack[:0], start)
		c := Component{X0: w, Y0: h}
		visit := func(q int) {
			if mask[q] && !seen[q] {
				seen[q] = true
				stack = append(stack, q)
			}
		}
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			x, y := p%w, p/w
			c.X0, c.Y0, c.X1, c.Y1 = min(c.X0, x), min(c.Y0, y), max(c.X1, x), max(c.Y1, y)
			c.Pixels = append(c.Pixels, p)
			if x > 0 {
				visit(p - 1)
			}
			if x+1 < w {
				visit(p + 1)
			}
			if y > 0 {
				visit(p - w)
			}
			if y+1 < h {
				visit(p + w)
			}
		}
		out = append(out, c)
	}
	return out
}

// ResizeLinearOpenCV is OpenCV's own 8-bit INTER_LINEAR, whose vertical pass
// shifts each row's term down before adding. (ResizeLinear rounds the whole
// sum once and cuts the edge weights, as LiteParse does.)
func ResizeLinearOpenCV(m Image, w, h int) Image {
	if w == m.W && h == m.H {
		return m
	}
	return resizeTaps(m, w, h, false, true)
}
