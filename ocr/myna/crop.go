package myna

import (
	"image"
	"math"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// The recogniser's line crops: the line sampled along its centre line, mapped
// to ink (0 paper, 1 ink) and resized to the recogniser's height.
const (
	cropHeight  = 32
	padY, padX  = 0.25, 0.25
	paperPct    = 90
	inkPct      = 3
	minContrast = 40.0
	darkMedian  = 100
	maxWidth    = 4096
	lightTail   = 0.03
)

// interpY is the centre line's height at x, constant beyond its ends.
func interpY(c [][2]float32, x float64) float32 {
	if x <= float64(c[0][0]) {
		return c[0][1]
	}
	for i := 1; i < len(c); i++ {
		x0, x1 := float64(c[i-1][0]), float64(c[i][0])
		if x < x1 {
			y0, y1 := float64(c[i-1][1]), float64(c[i][1])
			return float32((y1-y0)/(x1-x0)*(x-x0) + y0)
		}
	}
	return c[len(c)-1][1]
}

// straighten samples the page along the centre line as OpenCV's bilinear remap
// does, so that a curved or skewed line comes out level. Outside the page is
// white.
func straighten(g *image.Gray, centre [][2]float32, h float64) cv.Image {
	h = max(h, 2)
	half := cv.Round(h * (0.5 + padY))
	ext := h * padX
	if len(centre) == 1 {
		centre = [][2]float32{centre[0], {centre[0][0] + 1, centre[0][1]}}
	}
	first := int(math.Floor(float64(centre[0][0]) - ext))
	last := int(math.Ceil(float64(centre[len(centre)-1][0]) + ext))
	w, ph := g.Rect.Dx(), g.Rect.Dy()
	out := cv.New(max(last-first+1, 0), 2*half+1, 1)
	at := func(x, y int) int {
		if x < 0 || y < 0 || x >= w || y >= ph {
			return 255
		}
		return int(g.Pix[y*g.Stride+x])
	}
	for i := range out.W {
		x := first + i
		yc := interpY(centre, float64(x))
		for r := range out.H {
			fixed := cv.Round(float64(float32(yc+float32(r-half)) * 32))
			y, f := fixed>>5, fixed&31
			out.Pix[r*out.W+i] = byte((at(x, y)*(32-f) + at(x, y+1)*f + 16) >> 5)
		}
	}
	return out
}

func cumulate(hist *[256]int) (cum [256]int) {
	n := 0
	for i, v := range hist {
		n += v
		cum[i] = n
	}
	return cum
}

// above is the first value whose cumulative count exceeds k.
func above(cum *[256]int, k int) int {
	for i, v := range cum {
		if v > k {
			return i
		}
	}
	return 255
}

// histPercentile is NumPy's linear percentile of n values from their counts.
func histPercentile(cum *[256]int, n int, q float64) float64 {
	pos := float64(n-1) * q / 100
	lo := int(math.Floor(pos))
	a, b := above(cum, lo), above(cum, min(lo+1, n-1))
	return float64(a) + float64(b-a)*(pos-float64(lo))
}

// lightOnMid reports light type on a ground too light for the dark median
// rule, such as white text on a blue panel.
func lightOnMid(hist *[256]int, n int) bool {
	if n < 64 {
		return false
	}
	cum := cumulate(hist)
	med := above(&cum, n/2-1)
	if med < darkMedian {
		return false
	}
	dark, light := 0, 0
	for i, v := range hist {
		if i < med-40 {
			dark += v
		}
		if i >= med+41 {
			light += v
		}
	}
	return float64(dark)/float64(n) < 0.005 && float64(light)/float64(n) >= lightTail
}

// inkPlane maps a strip to ink, with its polarity and contrast normalised.
// flip reads the strip as light type whatever it looks like.
func inkPlane(st cv.Image, flip bool) cv.Plane {
	var hist [256]int
	for _, v := range st.Pix {
		hist[v]++
	}
	n := len(st.Pix)
	out := cv.NewPlane(st.W, st.H)
	if n == 0 {
		return out
	}
	flip = flip || lightOnMid(&hist, n)
	dark := float64(darkMedian)
	if flip {
		dark = 0
		for i := range 128 {
			hist[i], hist[255-i] = hist[255-i], hist[i]
		}
	}
	cum := cumulate(&hist)
	inv := histPercentile(&cum, n, 50) < dark
	if inv {
		for i := range 128 {
			hist[i], hist[255-i] = hist[255-i], hist[i]
		}
		cum = cumulate(&hist)
	}
	paper := histPercentile(&cum, n, paperPct)
	ink := min(histPercentile(&cum, n, inkPct), paper-minContrast)
	var lut [256]float32
	for i := range lut {
		v := i
		if flip {
			v = 255 - v
		}
		s := float32(v)
		if inv {
			s = 255 - s
		}
		lut[i] = min(max((float32(paper)-s)/float32(paper-ink), 0), 1)
	}
	for i, v := range st.Pix {
		out.Pix[i] = lut[v]
	}
	return out
}

// resizeCrop brings an ink strip to a recogniser's height, the width in
// proportion.
func resizeCrop(ink cv.Plane, height int) cv.Plane {
	w := min(maxWidth*height/cropHeight, max(8, cv.Round(float64(ink.W*height)/float64(max(ink.H, 1)))))
	if ink.H > height {
		return cv.ResizeAreaPlane(ink, w, height)
	}
	return cv.ResizeLinearPlane(ink, w, height)
}

// lineCrop is a line ready to read: column u of crop lies at page x = x0+u*sx.
type lineCrop struct {
	crop, ink cv.Plane
	x0, sx    float64
}

func cropLine(g *image.Gray, centre [][2]float32, h float64) lineCrop {
	ink := inkPlane(straighten(g, centre, h), false)
	out := resizeCrop(ink, cropHeight)
	return lineCrop{crop: out, ink: ink,
		x0: math.Floor(float64(centre[0][0]) - max(h, 2)*padX),
		sx: float64(ink.W) / float64(max(out.W, 1))}
}
