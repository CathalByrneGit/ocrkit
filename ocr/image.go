package ocr

import (
	"image"
	"image/color"
	"math"
)

// RGB is a compact 8-bit RGB raster used internally by the pipeline.
type RGB struct {
	W, H int
	Pix  []uint8 // len = W*H*3
}

// FromImage converts any image.Image to RGB (alpha composited over white).
func FromImage(img image.Image) *RGB {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	out := &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)}
	switch src := img.(type) {
	case *image.RGBA:
		for y := 0; y < h; y++ {
			row := src.Pix[(y)*src.Stride:]
			for x := 0; x < w; x++ {
				r, g, bb, a := row[x*4], row[x*4+1], row[x*4+2], row[x*4+3]
				i := (y*w + x) * 3
				if a == 255 {
					out.Pix[i], out.Pix[i+1], out.Pix[i+2] = r, g, bb
				} else { // premultiplied over white
					inv := 255 - uint16(a)
					out.Pix[i] = uint8(uint16(r) + inv)
					out.Pix[i+1] = uint8(uint16(g) + inv)
					out.Pix[i+2] = uint8(uint16(bb) + inv)
				}
			}
		}
	case *image.Gray:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				v := src.Pix[y*src.Stride+x]
				i := (y*w + x) * 3
				out.Pix[i], out.Pix[i+1], out.Pix[i+2] = v, v, v
			}
		}
	case *image.YCbCr:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				yi := src.YOffset(x+b.Min.X, y+b.Min.Y)
				ci := src.COffset(x+b.Min.X, y+b.Min.Y)
				r, g, bb := color.YCbCrToRGB(src.Y[yi], src.Cb[ci], src.Cr[ci])
				i := (y*w + x) * 3
				out.Pix[i], out.Pix[i+1], out.Pix[i+2] = r, g, bb
			}
		}
	default:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				r, g, bb, a := img.At(x+b.Min.X, y+b.Min.Y).RGBA()
				inv := 0xffff - a
				i := (y*w + x) * 3
				out.Pix[i] = uint8((r + inv) >> 8)
				out.Pix[i+1] = uint8((g + inv) >> 8)
				out.Pix[i+2] = uint8((bb + inv) >> 8)
			}
		}
	}
	return out
}

// ToImage converts back to a standard library image.
func (m *RGB) ToImage() *image.RGBA {
	img := image.NewRGBA(image.Rect(0, 0, m.W, m.H))
	for i := 0; i < m.W*m.H; i++ {
		img.Pix[i*4], img.Pix[i*4+1], img.Pix[i*4+2], img.Pix[i*4+3] = m.Pix[i*3], m.Pix[i*3+1], m.Pix[i*3+2], 255
	}
	return img
}

// Resize performs bilinear resampling (half-pixel centres, like OpenCV)
// when enlarging, and area averaging (like OpenCV's INTER_AREA) when
// shrinking in both directions, so thin strokes and dots survive.
func (m *RGB) Resize(w, h int) *RGB {
	if w < m.W && h < m.H {
		return m.resizeArea(w, h)
	}
	src := m
	for src.W >= 2*w && src.H >= 2*h && src.W >= 4 && src.H >= 4 {
		src = src.halve()
	}
	out := &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)}
	sx := float64(src.W) / float64(w)
	sy := float64(src.H) / float64(h)
	xs := make([]struct {
		x0, x1 int
		f      float32
	}, w)
	for x := range xs {
		fx := (float64(x)+0.5)*sx - 0.5
		fx = math.Max(0, fx)
		x0 := int(fx)
		if x0 > src.W-1 {
			x0 = src.W - 1
		}
		x1 := min(x0+1, src.W-1)
		xs[x].x0, xs[x].x1, xs[x].f = x0, x1, float32(fx-float64(x0))
	}
	for y := 0; y < h; y++ {
		fy := math.Max(0, (float64(y)+0.5)*sy-0.5)
		y0 := min(int(fy), src.H-1)
		y1 := min(y0+1, src.H-1)
		wy := float32(fy - float64(y0))
		r0 := src.Pix[y0*src.W*3:]
		r1 := src.Pix[y1*src.W*3:]
		for x, xx := range xs {
			for c := 0; c < 3; c++ {
				a := float32(r0[xx.x0*3+c]) + (float32(r0[xx.x1*3+c])-float32(r0[xx.x0*3+c]))*xx.f
				b := float32(r1[xx.x0*3+c]) + (float32(r1[xx.x1*3+c])-float32(r1[xx.x0*3+c]))*xx.f
				out.Pix[(y*w+x)*3+c] = uint8(a + (b-a)*wy + 0.5)
			}
		}
	}
	return out
}

func (m *RGB) halve() *RGB {
	w, h := m.W/2, m.H/2
	out := &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)}
	for y := 0; y < h; y++ {
		r0 := m.Pix[(2*y)*m.W*3:]
		r1 := m.Pix[(2*y+1)*m.W*3:]
		for x := 0; x < w; x++ {
			for c := 0; c < 3; c++ {
				s := int(r0[(2*x)*3+c]) + int(r0[(2*x+1)*3+c]) + int(r1[(2*x)*3+c]) + int(r1[(2*x+1)*3+c])
				out.Pix[(y*w+x)*3+c] = uint8((s + 2) / 4)
			}
		}
	}
	return out
}

// Rotate90 rotates the raster by k*90 degrees counter-clockwise.
func (m *RGB) Rotate90(k int) *RGB {
	k = ((k % 4) + 4) % 4
	if k == 0 {
		return m
	}
	w, h := m.W, m.H
	ow, oh := w, h
	if k%2 == 1 {
		ow, oh = h, w
	}
	out := &RGB{W: ow, H: oh, Pix: make([]uint8, len(m.Pix))}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var nx, ny int
			switch k {
			case 1: // CCW
				nx, ny = y, w-1-x
			case 2:
				nx, ny = w-1-x, h-1-y
			case 3: // CW
				nx, ny = h-1-y, x
			}
			copy(out.Pix[(ny*ow+nx)*3:(ny*ow+nx)*3+3], m.Pix[(y*w+x)*3:(y*w+x)*3+3])
		}
	}
	return out
}

func (m *RGB) sample(x, y float64, c int) float32 {
	// bilinear with border replicate
	x = math.Max(0, math.Min(float64(m.W-1), x))
	y = math.Max(0, math.Min(float64(m.H-1), y))
	x0, y0 := int(x), int(y)
	x1, y1 := min(x0+1, m.W-1), min(y0+1, m.H-1)
	fx, fy := float32(x-float64(x0)), float32(y-float64(y0))
	p := func(xx, yy int) float32 { return float32(m.Pix[(yy*m.W+xx)*3+c]) }
	a := p(x0, y0) + (p(x1, y0)-p(x0, y0))*fx
	b := p(x0, y1) + (p(x1, y1)-p(x0, y1))*fx
	return a + (b-a)*fy
}

// CropQuad extracts the quad region as an upright rectangle using a
// perspective warp (PaddleOCR get_rotate_crop_image).
func (m *RGB) CropQuad(q Quad) *RGB {
	cw := int(math.Max(dist(q[0], q[1]), dist(q[2], q[3])))
	ch := int(math.Max(dist(q[0], q[3]), dist(q[1], q[2])))
	cw, ch = max(cw, 1), max(ch, 1)
	dst := [4]Point{{0, 0}, {float64(cw), 0}, {float64(cw), float64(ch)}, {0, float64(ch)}}
	H := homography(dst, [4]Point(q))
	out := &RGB{W: cw, H: ch, Pix: make([]uint8, cw*ch*3)}
	for y := 0; y < ch; y++ {
		for x := 0; x < cw; x++ {
			fx, fy := float64(x), float64(y)
			d := H[6]*fx + H[7]*fy + H[8]
			sx := (H[0]*fx + H[1]*fy + H[2]) / d
			sy := (H[3]*fx + H[4]*fy + H[5]) / d
			for c := 0; c < 3; c++ {
				out.Pix[(y*cw+x)*3+c] = uint8(m.sample(sx, sy, c) + 0.5)
			}
		}
	}
	if float64(ch)/float64(cw) >= 1.5 {
		out = out.Rotate90(1)
	}
	return out
}

// areaWeights lists, for each output index, the source indices it covers
// and the fraction of each.
func areaWeights(src, dst int) [][]struct {
	i int
	f float32
} {
	scale := float64(src) / float64(dst)
	out := make([][]struct {
		i int
		f float32
	}, dst)
	for d := range out {
		a, b := float64(d)*scale, float64(d+1)*scale
		for i := int(a); i < src && float64(i) < b; i++ {
			lo, hi := math.Max(a, float64(i)), math.Min(b, float64(i+1))
			if hi > lo {
				out[d] = append(out[d], struct {
					i int
					f float32
				}{i, float32((hi - lo) / scale)})
			}
		}
	}
	return out
}

// resizeArea shrinks by averaging the source area under each output pixel.
func (m *RGB) resizeArea(w, h int) *RGB {
	xw, yw := areaWeights(m.W, w), areaWeights(m.H, h)
	// horizontal pass into a float buffer, then vertical
	tmp := make([]float32, m.H*w*3)
	for y := 0; y < m.H; y++ {
		row := m.Pix[y*m.W*3:]
		for x, ws := range xw {
			var acc [3]float32
			for _, e := range ws {
				for c := 0; c < 3; c++ {
					acc[c] += float32(row[e.i*3+c]) * e.f
				}
			}
			copy(tmp[(y*w+x)*3:], acc[:])
		}
	}
	out := &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)}
	for y, ws := range yw {
		for x := 0; x < w; x++ {
			var acc [3]float32
			for _, e := range ws {
				for c := 0; c < 3; c++ {
					acc[c] += tmp[(e.i*w+x)*3+c] * e.f
				}
			}
			for c := 0; c < 3; c++ {
				out.Pix[(y*w+x)*3+c] = uint8(min(255, max(0, acc[c]+0.5)))
			}
		}
	}
	return out
}

// Image returns the raster as an opaque image.
func (r *RGB) Image() image.Image {
	img := image.NewRGBA(image.Rect(0, 0, r.W, r.H))
	for i := 0; i < r.W*r.H; i++ {
		copy(img.Pix[i*4:i*4+3], r.Pix[i*3:i*3+3])
		img.Pix[i*4+3] = 255
	}
	return img
}
