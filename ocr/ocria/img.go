// Package ocria is a pure-Go port of the OCRia-nano reader of LiteParse
// (run-llama/liteparse, crates/liteparse/src/ocr/ocria, Apache-2.0): line
// detection, script routing, four recognisers and the page logic around
// them. The models are LlamaIndex's and are under their own licence; see
// models.OcriaLicense.
package ocria

import (
	"image"
	"math"
	"sync"
)

// img is an interleaved 8-bit image of ch channels.
type img struct {
	w, h, ch int
	pix      []byte
}

func newImg(w, h, ch int) *img { return &img{w: w, h: h, ch: ch, pix: make([]byte, w*h*ch)} }

// rgbImage converts any image to interleaved RGB.
func rgbImage(src image.Image) *img {
	b := src.Bounds()
	out := newImg(b.Dx(), b.Dy(), 3)
	i := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			r, g, bl, a := src.At(x, y).RGBA()
			if a != 0xffff { // over white, as a page is rendered
				r, g, bl = r+0xffff-a, g+0xffff-a, bl+0xffff-a
			}
			out.pix[i], out.pix[i+1], out.pix[i+2] = byte(r>>8), byte(g>>8), byte(bl>>8)
			i += 3
		}
	}
	return out
}

// gray is OpenCV's luma of an RGB image.
func (m *img) gray() *img {
	if m.ch == 1 {
		return m
	}
	out := newImg(m.w, m.h, 1)
	for i := range out.pix {
		p := m.pix[i*m.ch:]
		out.pix[i] = byte((uint32(p[0])*4899 + uint32(p[1])*9617 + uint32(p[2])*1868 + 1<<13) >> 14)
	}
	return out
}

// meanGray is the mean of the channels.
func (m *img) meanGray() *img {
	if m.ch == 1 {
		return m
	}
	out := newImg(m.w, m.h, 1)
	for i := range out.pix {
		s := 0
		for c := range m.ch {
			s += int(m.pix[i*m.ch+c])
		}
		out.pix[i] = byte(s / m.ch)
	}
	return out
}

// rot90 turns the image k quarter turns anticlockwise.
func (m *img) rot90(k int) *img {
	switch k % 4 {
	case 0:
		return m
	case 1:
		out := newImg(m.h, m.w, m.ch)
		for i := range out.h {
			for j := range out.w {
				copy(out.pix[(i*out.w+j)*m.ch:][:m.ch], m.pix[(j*m.w+m.w-1-i)*m.ch:])
			}
		}
		return out
	case 2:
		out := newImg(m.w, m.h, m.ch)
		n := m.w * m.h
		for i := range n {
			copy(out.pix[i*m.ch:][:m.ch], m.pix[(n-1-i)*m.ch:])
		}
		return out
	}
	return m.rot90(1).rot90(2)
}

// The resizers and warp below follow OpenCV's fixed-point arithmetic.

const resizeOne = 1 << 11

func cvRound(v float64) int { return int(math.RoundToEven(v)) }

func satShort(v float32) int32 {
	return int32(min(max(cvRound(float64(v)), math.MinInt16), math.MaxInt16))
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
		out[d] = tap{sx, satShort((1 - f) * resizeOne), satShort(f * resizeOne)}
	}
	return out
}

func resizeTaps(m *img, w, h int, area bool) *img {
	xt, yt := linearTaps(m.w, w, area), linearTaps(m.h, h, area)
	ch := m.ch
	rows := make([][]int32, m.h)
	row := func(y int) []int32 {
		if rows[y] != nil {
			return rows[y]
		}
		r := make([]int32, w*ch)
		line := m.pix[y*m.w*ch:]
		for dx, t := range xt {
			for c := range ch {
				s0 := int32(line[t.src*ch+c])
				if t.src+1 < m.w {
					r[dx*ch+c] = s0*t.a0 + int32(line[(t.src+1)*ch+c])*t.a1
				} else {
					r[dx*ch+c] = s0 * resizeOne
				}
			}
		}
		rows[y] = r
		return r
	}
	out := newImg(w, h, ch)
	for dy, t := range yt {
		r0, r1 := row(t.src), row(min(t.src+1, m.h-1))
		o := out.pix[dy*w*ch:]
		for i := range w * ch {
			v := (int64(r0[i])*int64(t.a0) + int64(r1[i])*int64(t.a1) + 1<<21) >> 22
			o[i] = byte(min(max(v, 0), 255))
		}
	}
	return out
}

func resizeLinear(m *img, w, h int) *img {
	if w == m.w && h == m.h {
		return m
	}
	return resizeTaps(m, w, h, false)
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

// resizeArea is OpenCV's INTER_AREA.
func resizeArea(m *img, w, h int) *img {
	if w == m.w && h == m.h {
		return m
	}
	sx, sy := float64(m.w)/float64(w), float64(m.h)/float64(h)
	if sx < 1 || sy < 1 {
		return resizeTaps(m, w, h, true)
	}
	ch := m.ch
	out := newImg(w, h, ch)
	if kx, ky := int(math.Round(sx)), int(math.Round(sy)); math.Abs(sx-float64(kx)) < 0x1p-52 && math.Abs(sy-float64(ky)) < 0x1p-52 {
		area := kx * ky
		for dy := range h {
			for dx := range w {
				for c := range ch {
					s := 0
					for yy := range ky {
						for xx := range kx {
							s += int(m.pix[((dy*ky+yy)*m.w+dx*kx+xx)*ch+c])
						}
					}
					v := (s + 2) >> 2
					if area != 4 {
						v = cvRound(float64(s) * float64(1/float32(area)))
					}
					out.pix[(dy*w+dx)*ch+c] = byte(min(v, 255))
				}
			}
		}
		return out
	}
	xt, yt := areaTab(m.w, w, sx), areaTab(m.h, h, sy)
	buf, sum, have := make([]float32, w*ch), make([]float32, w*ch), -1
	for dy, taps := range yt {
		clear(sum)
		for _, t := range taps {
			if have != t.src {
				clear(buf)
				line := m.pix[t.src*m.w*ch:]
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
		o := out.pix[dy*w*ch:]
		for i, s := range sum {
			o[i] = byte(min(max(cvRound(float64(s)), 0), 255))
		}
	}
	return out
}

// perspective solves the homography taking the src corners to the dst ones.
func perspective(src, dst quad) [9]float64 {
	var a [8][9]float64
	for i := range 4 {
		x, y := float64(src[i][0]), float64(src[i][1])
		u, v := float64(dst[i][0]), float64(dst[i][1])
		a[i] = [9]float64{x, y, 1, 0, 0, 0, -x * u, -y * u, u}
		a[i+4] = [9]float64{0, 0, 0, x, y, 1, -x * v, -y * v, v}
	}
	for col := range 8 {
		piv := col
		for r := col + 1; r < 8; r++ {
			if math.Abs(a[r][col]) >= math.Abs(a[piv][col]) {
				piv = r
			}
		}
		a[col], a[piv] = a[piv], a[col]
		d := a[col][col]
		if math.Abs(d) < 1e-300 {
			continue
		}
		for r := range 8 {
			if f := a[r][col] / d; r != col && f != 0 {
				for k := col; k < 9; k++ {
					a[r][k] -= float64(f * a[col][k])
				}
			}
		}
	}
	var m [9]float64
	for i := range 8 {
		if a[i][i] != 0 {
			m[i] = a[i][8] / a[i][i]
		}
	}
	m[8] = 1
	return m
}

func invert3(m [9]float64) [9]float64 {
	det := float64(m[0]*(float64(m[4]*m[8])-float64(m[5]*m[7]))) - float64(m[1]*(float64(m[3]*m[8])-float64(m[5]*m[6]))) +
		float64(m[2]*(float64(m[3]*m[7])-float64(m[4]*m[6])))
	if det == 0 {
		return [9]float64{}
	}
	d := 1 / det
	sub := func(a, b, c, e int) float64 { return (float64(m[a]*m[b]) - float64(m[c]*m[e])) * d }
	return [9]float64{
		sub(4, 8, 5, 7), sub(2, 7, 1, 8), sub(1, 5, 2, 4),
		sub(5, 6, 3, 8), sub(0, 8, 2, 6), sub(2, 3, 0, 5),
		sub(3, 7, 4, 6), sub(1, 6, 0, 7), sub(0, 4, 1, 3),
	}
}

const (
	interBits  = 5
	interTab   = 1 << interBits
	remapScale = 1 << 15
)

func cubicCoeffs(x float32) [4]float32 {
	const a = -0.75
	x1, y := x+1, 1-x
	c0 := float32((float32((float32(a*x1)-float32(5*a))*x1)+float32(8*a))*x1) - float32(4*a)
	c1 := float32(float32(float32((float32((a+2)*x)-(a+3))*x)*x) + 1)
	c2 := float32(float32(float32((float32((a+2)*y)-(a+3))*y)*y) + 1)
	return [4]float32{c0, c1, c2, 1 - c0 - c1 - c2}
}

var bicubicTab = sync.OnceValue(func() [][16]int32 {
	tab := make([][16]int32, 0, interTab*interTab)
	for iy := range interTab {
		for ix := range interTab {
			vy, vx := cubicCoeffs(float32(iy)/interTab), cubicCoeffs(float32(ix)/interTab)
			var t [16]int32
			var sum int32
			for i := range 4 {
				for j := range 4 {
					v := float32(vy[i] * vx[j])
					t[i*4+j] = satShort(v * remapScale)
					sum += t[i*4+j]
				}
			}
			if sum != remapScale {
				diff := sum - remapScale
				small, big := 2*4+2, 2*4+2
				for k1 := 2; k1 < 4; k1++ {
					for k2 := 2; k2 < 4; k2++ {
						if t[k1*4+k2] < t[small] {
							small = k1*4 + k2
						} else if t[k1*4+k2] > t[big] {
							big = k1*4 + k2
						}
					}
				}
				if diff < 0 {
					t[big] -= diff
				} else {
					t[small] -= diff
				}
			}
			tab = append(tab, t)
		}
	}
	return tab
})

// warpCubic is OpenCV's warpPerspective with INTER_CUBIC, edges replicated.
func warpCubic(m *img, h [9]float64, w, ht int) *img {
	inv, tab, ch := invert3(h), bicubicTab(), m.ch
	out := newImg(w, ht, ch)
	for y := range ht {
		for x := range w {
			xf, yf := float64(x), float64(y)
			x0 := float64(inv[0]*xf) + float64(inv[1]*yf) + inv[2]
			y0 := float64(inv[3]*xf) + float64(inv[4]*yf) + inv[5]
			ww := float64(inv[6]*xf) + float64(inv[7]*yf) + inv[8]
			if ww != 0 {
				ww = interTab / ww
			}
			xi := cvRound(min(max(x0*ww, math.MinInt32), math.MaxInt32))
			yi := cvRound(min(max(y0*ww, math.MinInt32), math.MaxInt32))
			sx, sy := xi>>interBits, yi>>interBits
			wt := &tab[(yi&(interTab-1))*interTab+(xi&(interTab-1))]
			var sum [4]int64
			for i := range 4 {
				yy := min(max(sy-1+i, 0), m.h-1)
				row := m.pix[yy*m.w*ch:]
				for j := range 4 {
					xx := min(max(sx-1+j, 0), m.w-1)
					wv := int64(wt[i*4+j])
					for c := range ch {
						sum[c] += int64(row[xx*ch+c]) * wv
					}
				}
			}
			o := out.pix[(y*w+x)*ch:]
			for c := range ch {
				o[c] = byte(min(max((sum[c]+1<<14)>>15, 0), 255))
			}
		}
	}
	return out
}

type component struct {
	x0, y0, x1, y1 int
	pixels         []int // y*w+x
}

// components4 finds the 4-connected regions of a mask.
func components4(mask []bool, w, h int) []component {
	seen := make([]bool, w*h)
	var out []component
	var stack []int
	for start := range w * h {
		if !mask[start] || seen[start] {
			continue
		}
		seen[start] = true
		stack = append(stack[:0], start)
		c := component{x0: w, y0: h}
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
			c.x0, c.y0, c.x1, c.y1 = min(c.x0, x), min(c.y0, y), max(c.x1, x), max(c.y1, y)
			c.pixels = append(c.pixels, p)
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

// otsu is Otsu's threshold of a histogram of n values.
func otsu(hist *[256]float64, n float64) byte {
	n = math.Max(n, 1)
	var w, mu float64
	var cw, cmu [256]float64
	for i := range 256 {
		w += hist[i] / n
		mu += float64(hist[i] / n * float64(i))
		cw[i], cmu[i] = w, mu
	}
	total, best, at := cmu[255], math.Inf(-1), 0
	for i := range 256 {
		d := float64(total*cw[i]) - cmu[i]
		s := d * d / (cw[i] * (1 - cw[i]))
		if !math.IsInf(s, 0) && !math.IsNaN(s) && s > best {
			best, at = s, i
		}
	}
	return byte(at)
}
