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

	"github.com/CathalByrneGit/ocrkit/internal/cv"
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

func (m *img) view() cv.Image { return cv.Image{W: m.w, H: m.h, Ch: m.ch, Pix: m.pix} }

func fromCV(m cv.Image) *img { return &img{w: m.W, h: m.H, ch: m.Ch, pix: m.Pix} }

func resizeArea(m *img, w, h int) *img   { return fromCV(cv.ResizeArea(m.view(), w, h)) }
func resizeLinear(m *img, w, h int) *img { return fromCV(cv.ResizeLinear(m.view(), w, h)) }

// The warp below follows OpenCV's fixed-point arithmetic.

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
					t[i*4+j] = cv.SatShort(v * remapScale)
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
			xi := cv.Round(min(max(x0*ww, math.MinInt32), math.MaxInt32))
			yi := cv.Round(min(max(y0*ww, math.MinInt32), math.MaxInt32))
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
