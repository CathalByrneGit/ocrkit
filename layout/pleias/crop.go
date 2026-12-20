package pleias

import (
	"image"
	"math"
	"sort"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

const (
	cropH    = 64
	cropMaxW = 512
	cropPad  = 0.18
)

// cropLine is rec.py's crop_rec_line for an axis-aligned box: the box grown
// by 9% of its height on each side, resampled to 64 px high with bilinear
// interpolation as OpenCV 5's warpPerspective computes it (float32,
// replicated borders). It returns nil when Pleias would.
func cropLine(g *image.Gray, b ocr.Rect) (pix []uint8, w int) {
	h, bw := b.Y1-b.Y0, b.X1-b.X0
	if h < 3 || bw < 3 {
		return nil, 0
	}
	p := float32(cropPad) * 0.5 * float32(h)
	qx0, qy0 := float32(b.X0)-p, float32(b.Y0)-p
	qx1, qy1 := float32(b.X1)+p, float32(b.Y1)+p
	h2, w2 := h*(1+cropPad), bw+cropPad*h
	W := int(math.RoundToEven(w2 * cropH / h2))
	if W < 4 || W > cropMaxW {
		return nil, 0
	}
	bd := g.Bounds()
	gw, gh := bd.Dx(), bd.Dy()
	at := func(x, y int) float32 {
		return float32(g.Pix[clampI(y, 0, gh-1)*g.Stride+clampI(x, 0, gw-1)])
	}
	sx := (float64(qx1) - float64(qx0)) / float64(W)
	sy := (float64(qy1) - float64(qy0)) / cropH
	pix = make([]uint8, W*cropH)
	for y := 0; y < cropH; y++ {
		Y := float32(float64(qy0) + float64(y)*sy)
		iy := int(math.Floor(float64(Y)))
		ay := Y - float32(iy)
		for x := 0; x < W; x++ {
			X := float32(float64(qx0) + float64(x)*sx)
			ix := int(math.Floor(float64(X)))
			ax := X - float32(ix)
			p00, p01, p10, p11 := at(ix, iy), at(ix+1, iy), at(ix, iy+1), at(ix+1, iy+1)
			v0 := p00 + (p01-p00)*ax
			v1 := p10 + (p11-p10)*ax
			v := math.RoundToEven(float64(v0 + (v1-v0)*ay))
			pix[y*W+x] = uint8(min(max(v, 0), 255))
		}
	}
	return pix, W
}

// percentile is numpy's linear-interpolation percentile.
func percentile(sorted []float64, q float64) float64 {
	n := len(sorted)
	pos := q / 100 * float64(n-1)
	lo := int(math.Floor(pos))
	hi := min(lo+1, n-1)
	t := pos - float64(lo)
	a, b := sorted[lo], sorted[hi]
	if t >= 0.5 {
		return b - (b-a)*(1-t)
	}
	return a + (b-a)*t
}

func sortedF(v []float64) []float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	return s
}

// visFeats is layout.py's vis_feats: ink statistics of each line's crop.
func visFeats(g *image.Gray, ls []pline) [][]float32 {
	out := make([][]float32, len(ls))
	for n, l := range ls {
		out[n] = make([]float32, 8)
		c, W := cropLine(g, l.BBox)
		if c == nil || len(c) < 16 {
			continue
		}
		cf := make([]float64, len(c))
		for i, v := range c {
			cf[i] = float64(v)
		}
		s := sortedF(cf)
		lo, med, hi := percentile(s, 2), percentile(s, 50), percentile(s, 98)
		dark := hi-med > 2*(med-lo)+8
		if dark {
			for i := range cf {
				cf[i] = 255 - cf[i]
			}
			s = sortedF(cf)
		}
		contrast := (percentile(s, 98) - percentile(s, 2)) / 255
		ink := make([]float32, len(cf))
		inkF := make([]float64, len(cf))
		var sum, strokeSum float64
		strokeN := 0
		for i, v := range cf {
			ink[i] = 1 - float32(v)/255
			inkF[i] = float64(ink[i])
			sum += inkF[i]
			if ink[i] > 0.25 {
				strokeSum += inkF[i]
				strokeN++
			}
		}
		inkMean := sum / float64(len(ink))
		p90 := float64(float32(percentile(sortedF(inkF), 90)))
		stroke := 0.0
		if strokeN > 0 {
			stroke = strokeSum / float64(strokeN)
		}
		// row profile, its 5%..95% extent
		rowInk := make([]float32, cropH)
		var tot float64
		for y := 0; y < cropH; y++ {
			var rs float64
			for x := 0; x < W; x++ {
				rs += inkF[y*W+x]
			}
			rowInk[y] = float32(rs / float64(W))
			tot += float64(rowInk[y])
		}
		vext := 0.0
		if tot > 1e-4 {
			var cum float32
			i05, i95 := -1, -1
			for y := 0; y < cropH; y++ {
				cum += rowInk[y]
				cdf := cum / float32(tot)
				if i05 < 0 && cdf >= 0.05 {
					i05 = y
				}
				if i95 < 0 && cdf >= 0.95 {
					i95 = y
				}
			}
			if i05 < 0 {
				i05 = cropH
			}
			if i95 < 0 {
				i95 = cropH
			}
			vext = float64(i95-i05) / 64
		}
		h3 := max(1, cropH/3)
		var top, bot float64
		for i := 0; i < h3*W; i++ {
			top += inkF[i]
		}
		for i := 2 * h3 * W; i < cropH*W; i++ {
			bot += inkF[i]
		}
		tb := top/float64(h3*W) - bot/float64((cropH-2*h3)*W)
		fill := 0
		for x := 0; x < W; x++ {
			for y := 0; y < cropH; y++ {
				if ink[y*W+x] > 0.20 {
					fill++
					break
				}
			}
		}
		out[n] = []float32{
			float32(b2f(dark)), float32(inkMean), float32(contrast), float32(p90),
			float32(stroke), float32(vext), float32(tb), float32(float64(fill) / float64(W)),
		}
	}
	return out
}
