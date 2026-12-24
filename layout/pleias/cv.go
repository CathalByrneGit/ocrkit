package pleias

import (
	"image"
	"math"
	"sort"
)

// This file holds the OpenCV 5.1 image operations Pleias-OCR uses, written
// to give the same bytes as cv2 on 8-bit single-channel images. The tests
// check each against vectors made by cv2 itself (testdata/engine/cv2ops.json).

// gray is an 8-bit single-channel image, row-major, no padding.
type gray struct {
	W, H int
	Pix  []uint8
}

func newGray(w, h int) *gray { return &gray{W: w, H: h, Pix: make([]uint8, w*h)} }

func (g *gray) at(x, y int) uint8 { return g.Pix[y*g.W+x] }

// toGray views an *image.Gray as a gray, sharing its pixels when the
// layout allows and copying otherwise.
func toGray(m *image.Gray) *gray {
	b := m.Bounds()
	if b.Min == (image.Point{}) && m.Stride == b.Dx() {
		return &gray{W: b.Dx(), H: b.Dy(), Pix: m.Pix[:b.Dx()*b.Dy()]}
	}
	g := newGray(b.Dx(), b.Dy())
	for y := 0; y < g.H; y++ {
		copy(g.Pix[y*g.W:(y+1)*g.W], m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):])
	}
	return g
}

func (g *gray) image() *image.Gray {
	return &image.Gray{Pix: g.Pix, Stride: g.W, Rect: image.Rect(0, 0, g.W, g.H)}
}

// roundEven is cvRound: round half to even, as lrint does.
func roundEven(v float64) int { return int(math.RoundToEven(v)) }

func sat8(v int) uint8 { return uint8(min(max(v, 0), 255)) }

// fma32 is a float32 fused multiply-add.
func fma32(a, b, c float32) float32 { return float32(math.FMA(float64(a), float64(b), float64(c))) }

// resizeArea is cv2.resize with INTER_AREA.
func resizeArea(g *gray, w, h int) *gray { return resize(g, w, h, true) }

// resizeLinear is cv2.resize with INTER_LINEAR.
func resizeLinear(g *gray, w, h int) *gray { return resize(g, w, h, false) }

func resize(g *gray, w, h int, area bool) *gray {
	if w == g.W && h == g.H {
		out := newGray(w, h)
		copy(out.Pix, g.Pix)
		return out
	}
	return resizeInv(g, w, h, float64(w)/float64(g.W), float64(h)/float64(g.H), area)
}

// resizeBy is cv2.resize(fx=k, fy=k): the output size is rounded, and the
// sampling step stays 1/k.
func resizeBy(g *gray, k float64, area bool) *gray {
	w, h := max(1, roundEven(float64(g.W)*k)), max(1, roundEven(float64(g.H)*k))
	return resizeInv(g, w, h, k, k, area)
}

func resizeInv(g *gray, w, h int, invX, invY float64, area bool) *gray {
	sx, sy := 1/invX, 1/invY
	isx, isy := roundEven(sx), roundEven(sy)
	fast := math.Abs(sx-float64(isx)) < 2.220446049250313e-16 && math.Abs(sy-float64(isy)) < 2.220446049250313e-16
	if !area && fast && isx == 2 && isy == 2 {
		area = true
	}
	if area && sx >= 1 && sy >= 1 {
		if fast {
			return resizeAreaFast(g, w, h, isx, isy)
		}
		return resizeAreaGeneric(g, w, h, sx, sy)
	}
	return resizeSeparable(g, w, h, sx, sy, invX, invY, area)
}

func resizeAreaFast(g *gray, w, h, kx, ky int) *gray {
	out := newGray(w, h)
	area := kx * ky
	scale := float32(1) / float32(area)
	dw1 := g.W / kx
	for dy := 0; dy < h; dy++ {
		sy0 := dy * ky
		D := out.Pix[dy*w : (dy+1)*w]
		if sy0 >= g.H {
			continue
		}
		wFull := 0
		if sy0+ky <= g.H {
			wFull = dw1
		}
		dx := 0
		for ; dx < wFull; dx++ {
			sum := 0
			for yy := 0; yy < ky; yy++ {
				row := g.Pix[(sy0+yy)*g.W+dx*kx:]
				for xx := 0; xx < kx; xx++ {
					sum += int(row[xx])
				}
			}
			if kx == 2 && ky == 2 {
				D[dx] = uint8((sum + 2) >> 2)
			} else {
				D[dx] = sat8(roundEven(float64(float32(sum) * scale)))
			}
		}
		for ; dx < w; dx++ {
			sum, count := 0, 0
			sx0 := dx * kx
			for yy := 0; yy < ky && sy0+yy < g.H; yy++ {
				for xx := 0; xx < kx && sx0+xx < g.W; xx++ {
					sum += int(g.Pix[(sy0+yy)*g.W+sx0+xx])
					count++
				}
			}
			if count > 0 {
				D[dx] = sat8(roundEven(float64(float32(sum) / float32(count))))
			}
		}
	}
	return out
}

type decimate struct {
	si, di int
	alpha  float32
}

func areaTab(ssize, dsize int, scale float64) []decimate {
	var tab []decimate
	for dx := 0; dx < dsize; dx++ {
		fsx1 := float64(dx) * scale
		fsx2 := fsx1 + scale
		cell := math.Min(scale, float64(ssize)-fsx1)
		sx1, sx2 := int(math.Ceil(fsx1)), int(math.Floor(fsx2))
		sx2 = min(sx2, ssize-1)
		sx1 = min(sx1, sx2)
		if float64(sx1)-fsx1 > 1e-3 {
			tab = append(tab, decimate{sx1 - 1, dx, float32((float64(sx1) - fsx1) / cell)})
		}
		for sx := sx1; sx < sx2; sx++ {
			tab = append(tab, decimate{sx, dx, float32(1.0 / cell)})
		}
		if fsx2-float64(sx2) > 1e-3 {
			tab = append(tab, decimate{sx2, dx, float32(math.Min(math.Min(fsx2-float64(sx2), 1), cell) / cell)})
		}
	}
	return tab
}

func resizeAreaGeneric(g *gray, w, h int, sx, sy float64) *gray {
	xt, yt := areaTab(g.W, w, sx), areaTab(g.H, h, sy)
	out := newGray(w, h)
	buf := make([]float32, w)
	sum := make([]float32, w)
	store := func(dy int) {
		for i, v := range sum {
			out.Pix[dy*w+i] = sat8(roundEven(float64(v)))
		}
	}
	prev := yt[0].di
	for j, e := range yt {
		row := g.Pix[e.si*g.W:]
		for i := range buf {
			buf[i] = 0
		}
		for _, x := range xt {
			buf[x.di] += float32(row[x.si]) * x.alpha
		}
		if j == 0 || e.di != prev {
			if j > 0 {
				store(prev)
			}
			for i := range sum {
				sum[i] = e.alpha * buf[i]
			}
			prev = e.di
		} else {
			for i := range sum {
				sum[i] += e.alpha * buf[i]
			}
		}
	}
	store(prev)
	return out
}

// resizeSeparable is OpenCV's fixed-point two-tap resize, used by
// INTER_LINEAR and by INTER_AREA when enlarging.
func resizeSeparable(g *gray, w, h int, sx, sy, invX, invY float64, area bool) *gray {
	const one = 2048
	coef := func(f float32) (int32, int32) {
		return int32(roundEven(float64((1 - f) * one))), int32(roundEven(float64(f * one)))
	}
	xofs := make([]int, w)
	alpha := make([][2]int32, w)
	xmax := w
	for dx := 0; dx < w; dx++ {
		var fx float32
		var s int
		if !area {
			fx = float32((float64(dx)+0.5)*sx - 0.5)
			s = int(math.Floor(float64(fx)))
			fx -= float32(s)
		} else {
			s = int(math.Floor(float64(dx) * sx))
			fx = float32(float64(dx+1) - float64(s+1)*invX)
			if fx <= 0 {
				fx = 0
			} else {
				fx -= float32(math.Floor(float64(fx)))
			}
		}
		if s < 0 {
			fx, s = 0, 0
		}
		if s+1 >= g.W {
			xmax = min(xmax, dx)
			if s >= g.W-1 {
				fx, s = 0, g.W-1
			}
		}
		xofs[dx] = s
		a0, a1 := coef(fx)
		alpha[dx] = [2]int32{a0, a1}
	}
	hrow := func(y int) []int32 {
		S := g.Pix[y*g.W:]
		D := make([]int32, w)
		for dx := 0; dx < w; dx++ {
			s := xofs[dx]
			if dx < xmax {
				D[dx] = int32(S[s])*alpha[dx][0] + int32(S[s+1])*alpha[dx][1]
			} else {
				D[dx] = int32(S[s]) * one
			}
		}
		return D
	}
	out := newGray(w, h)
	clip := func(v int) int { return min(max(v, 0), g.H-1) }
	for dy := 0; dy < h; dy++ {
		var fy float32
		var s int
		if !area {
			fy = float32((float64(dy)+0.5)*sy - 0.5)
			s = int(math.Floor(float64(fy)))
			fy -= float32(s)
		} else {
			s = int(math.Floor(float64(dy) * sy))
			fy = float32(float64(dy+1) - float64(s+1)*invY)
			if fy <= 0 {
				fy = 0
			} else {
				fy -= float32(math.Floor(float64(fy)))
			}
		}
		b0, b1 := coef(fy)
		r0, r1 := hrow(clip(s)), hrow(clip(s+1))
		for x := 0; x < w; x++ {
			v := ((b0*(r0[x]>>4))>>16 + (b1*(r1[x]>>4))>>16 + 2) >> 2
			out.Pix[dy*w+x] = sat8(int(v))
		}
	}
	return out
}

// perspective is cv2.getPerspectiveTransform: the homography taking src
// to dst, solved in float64 with partial pivoting.
func perspective(src, dst [4][2]float32) [9]float64 {
	var a [8][9]float64
	for i := 0; i < 4; i++ {
		x, y := float64(src[i][0]), float64(src[i][1])
		u, v := float64(dst[i][0]), float64(dst[i][1])
		a[i] = [9]float64{x, y, 1, 0, 0, 0, -x * u, -y * u, u}
		a[i+4] = [9]float64{0, 0, 0, x, y, 1, -x * v, -y * v, v}
	}
	for c := 0; c < 8; c++ {
		p := c
		for r := c + 1; r < 8; r++ {
			if math.Abs(a[r][c]) > math.Abs(a[p][c]) {
				p = r
			}
		}
		a[c], a[p] = a[p], a[c]
		for r := c + 1; r < 8; r++ {
			f := a[r][c] / a[c][c]
			for k := c; k < 9; k++ {
				a[r][k] -= f * a[c][k]
			}
		}
	}
	var x [8]float64
	for r := 7; r >= 0; r-- {
		s := a[r][8]
		for k := r + 1; k < 8; k++ {
			s -= a[r][k] * x[k]
		}
		x[r] = s / a[r][r]
	}
	return [9]float64{x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1}
}

// invert3 is OpenCV's closed-form 3x3 inverse (DECOMP_LU on 3x3).
func invert3(m [9]float64) [9]float64 {
	d := m[0]*(m[4]*m[8]-m[5]*m[7]) - m[1]*(m[3]*m[8]-m[5]*m[6]) + m[2]*(m[3]*m[7]-m[4]*m[6])
	if d == 0 {
		return [9]float64{}
	}
	d = 1 / d
	return [9]float64{
		(m[4]*m[8] - m[5]*m[7]) * d, (m[2]*m[7] - m[1]*m[8]) * d, (m[1]*m[5] - m[2]*m[4]) * d,
		(m[5]*m[6] - m[3]*m[8]) * d, (m[0]*m[8] - m[2]*m[6]) * d, (m[2]*m[3] - m[0]*m[5]) * d,
		(m[3]*m[7] - m[4]*m[6]) * d, (m[1]*m[6] - m[0]*m[7]) * d, (m[0]*m[4] - m[1]*m[3]) * d,
	}
}

// warp is cv2.warpPerspective(g, m, (w, h)) with INTER_LINEAR (INTER_AREA
// is the same there) and BORDER_REPLICATE. The source position of each
// pixel is computed in float64 from the inverse matrix and rounded to
// float32; the bilinear blend is float32. This is what the installed cv2
// 5.1 gives, byte for byte, on the test vectors.
func warp(g *gray, m [9]float64, w, h int) *gray {
	inv := invert3(m)
	out := newGray(w, h)
	px := func(x, y int) float32 {
		return float32(g.Pix[min(max(y, 0), g.H-1)*g.W+min(max(x, 0), g.W-1)])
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

// components is cv2.connectedComponentsWithStats with connectivity 8 on a
// 0/non-zero map. Labels are numbered as OpenCV's block-based scan numbers
// them: by the first 2x2 block (in row-pair, column-pair order) holding a
// pixel of the component. stats rows are left, top, width, height, area;
// row 0 is the background.
func components(bin []uint8, w, h int) (n int, lab []int32, stats [][5]int) {
	parent := make([]int32, 0, 64)
	find := func(i int32) int32 {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	union := func(a, b int32) {
		a, b = find(a), find(b)
		if a < b {
			parent[b] = a
		} else if b < a {
			parent[a] = b
		}
	}
	prov := make([]int32, w*h)
	for i := range prov {
		prov[i] = -1
	}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if bin[y*w+x] == 0 {
				continue
			}
			cur := int32(-1)
			for _, d := range [4][2]int{{-1, -1}, {0, -1}, {1, -1}, {-1, 0}} {
				nx, ny := x+d[0], y+d[1]
				if nx < 0 || ny < 0 || nx >= w {
					continue
				}
				if l := prov[ny*w+nx]; l >= 0 {
					if cur < 0 {
						cur = l
					} else {
						union(cur, l)
					}
				}
			}
			if cur < 0 {
				cur = int32(len(parent))
				parent = append(parent, cur)
			}
			prov[y*w+x] = cur
		}
	}
	// order roots by their first 2x2 block
	type key struct{ by, bx int }
	first := map[int32]key{}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			l := prov[y*w+x]
			if l < 0 {
				continue
			}
			r := find(l)
			k := key{y >> 1, x >> 1}
			if f, ok := first[r]; !ok || k.by < f.by || (k.by == f.by && k.bx < f.bx) {
				first[r] = k
			}
		}
	}
	roots := make([]int32, 0, len(first))
	for r := range first {
		roots = append(roots, r)
	}
	sort.Slice(roots, func(i, j int) bool {
		a, b := first[roots[i]], first[roots[j]]
		return a.by < b.by || (a.by == b.by && a.bx < b.bx)
	})
	final := map[int32]int32{}
	for i, r := range roots {
		final[r] = int32(i + 1)
	}
	n = len(roots) + 1
	lab = make([]int32, w*h)
	box := make([][4]int, n) // x0 y0 x1 y1
	for i := range box {
		box[i] = [4]int{w, h, -1, -1}
	}
	stats = make([][5]int, n)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			var l int32
			if p := prov[y*w+x]; p >= 0 {
				l = final[find(p)]
			}
			lab[y*w+x] = l
			b := &box[l]
			b[0], b[1] = min(b[0], x), min(b[1], y)
			b[2], b[3] = max(b[2], x), max(b[3], y)
			stats[l][4]++
		}
	}
	for i, b := range box {
		if stats[i][4] == 0 {
			continue
		}
		stats[i][0], stats[i][1] = b[0], b[1]
		stats[i][2], stats[i][3] = b[2]-b[0]+1, b[3]-b[1]+1
	}
	return n, lab, stats
}

// adaptiveMean is cv2.adaptiveThreshold(g, 1, ADAPTIVE_THRESH_MEAN_C,
// THRESH_BINARY_INV, block, c): 1 where a pixel is at least c darker than
// its block x block mean (borders replicated, mean rounded).
func adaptiveMean(g *gray, block int, c float64) []uint8 {
	r, area := block/2, block*block
	w, h := g.W, g.H
	idelta := int(math.Floor(c))
	px := func(x, y int) int { return int(g.Pix[min(max(y, 0), h-1)*w+min(max(x, 0), w-1)]) }
	hs := make([]int, w*h)
	for y := 0; y < h; y++ {
		s := 0
		for x := -r; x <= r; x++ {
			s += px(x, y)
		}
		for x := 0; x < w; x++ {
			hs[y*w+x] = s
			s += px(x+r+1, y) - px(x-r, y)
		}
	}
	out := make([]uint8, w*h)
	for x := 0; x < w; x++ {
		col := func(y int) int { return hs[min(max(y, 0), h-1)*w+x] }
		s := 0
		for y := -r; y <= r; y++ {
			s += col(y)
		}
		for y := 0; y < h; y++ {
			mean := (s + area/2) / area
			if int(g.Pix[y*w+x])-mean <= -idelta {
				out[y*w+x] = 1
			}
			s += col(y+r+1) - col(y-r)
		}
	}
	return out
}

// ellipseKernel is cv2.getStructuringElement(MORPH_ELLIPSE, (kw, kh)).
func ellipseKernel(kw, kh int) []bool {
	k := make([]bool, kw*kh)
	r, c := kh/2, kw/2
	inv := 0.0
	if r > 0 {
		inv = 1 / float64(r*r)
	}
	for i := 0; i < kh; i++ {
		dy := i - r
		if abs(dy) > r {
			continue
		}
		dx := roundEven(float64(c) * math.Sqrt(float64(r*r-dy*dy)*inv))
		j1, j2 := max(c-dx, 0), min(c+dx+1, kw)
		for j := j1; j < j2; j++ {
			k[i*kw+j] = true
		}
	}
	return k
}

func abs(v int) int {
	if v < 0 {
		return -v
	}
	return v
}

// morph dilates (max) or erodes (min) a 0/1 map with kernel k (kw x kh,
// anchor at its centre); pixels outside the image are ignored.
func morph(src []uint8, w, h int, k []bool, kw, kh int, dilate bool) []uint8 {
	out := make([]uint8, w*h)
	ax, ay := kw/2, kh/2
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := uint8(1)
			if dilate {
				v = 0
			}
		scan:
			for i := 0; i < kh; i++ {
				yy := y + i - ay
				if yy < 0 || yy >= h {
					continue
				}
				for j := 0; j < kw; j++ {
					xx := x + j - ax
					if !k[i*kw+j] || xx < 0 || xx >= w {
						continue
					}
					p := src[yy*w+xx]
					if dilate && p != 0 {
						v = 1
						break scan
					}
					if !dilate && p == 0 {
						v = 0
						break scan
					}
				}
			}
			out[y*w+x] = v
		}
	}
	return out
}

// closeEllipse is cv2.morphologyEx(MORPH_CLOSE) with an ellipse kernel.
func closeEllipse(bin []uint8, w, h, kw, kh int) []uint8 {
	k := ellipseKernel(kw, kh)
	return morph(morph(bin, w, h, k, kw, kh, true), w, h, k, kw, kh, false)
}

// dilateRect is cv2.dilate with a kw x kh rectangle.
func dilateRect(bin []uint8, w, h, kw, kh int) []uint8 {
	k := make([]bool, kw*kh)
	for i := range k {
		k[i] = true
	}
	return morph(bin, w, h, k, kw, kh, true)
}

// percentileU8 is np.percentile (linear) over 8-bit values.
func percentileU8(pix []uint8, qs ...float64) []float64 {
	var hist [256]int
	for _, p := range pix {
		hist[p]++
	}
	nth := func(i int) float64 {
		for v := 0; v < 256; v++ {
			if i < hist[v] {
				return float64(v)
			}
			i -= hist[v]
		}
		return 255
	}
	n := len(pix)
	out := make([]float64, len(qs))
	for k, q := range qs {
		pos := q / 100 * float64(n-1)
		lo := int(math.Floor(pos))
		hi := min(lo+1, n-1)
		t := pos - float64(lo)
		a, b := nth(lo), nth(hi)
		if t >= 0.5 {
			out[k] = b - (b-a)*(1-t)
		} else {
			out[k] = a + (b-a)*t
		}
	}
	return out
}

// rot90 is np.rot90(g, k): k quarter turns counter-clockwise.
func rot90(g *gray, k int) *gray {
	k = ((k % 4) + 4) % 4
	switch k {
	case 0:
		out := newGray(g.W, g.H)
		copy(out.Pix, g.Pix)
		return out
	case 2:
		out := newGray(g.W, g.H)
		for y := 0; y < g.H; y++ {
			for x := 0; x < g.W; x++ {
				out.Pix[y*g.W+x] = g.Pix[(g.H-1-y)*g.W+g.W-1-x]
			}
		}
		return out
	}
	out := newGray(g.H, g.W)
	for i := 0; i < out.H; i++ {
		for j := 0; j < out.W; j++ {
			if k == 1 {
				out.Pix[i*out.W+j] = g.Pix[j*g.W+g.W-1-i]
			} else {
				out.Pix[i*out.W+j] = g.Pix[(g.H-1-j)*g.W+i]
			}
		}
	}
	return out
}
