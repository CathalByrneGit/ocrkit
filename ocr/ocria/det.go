package ocria

import (
	"math"
	"slices"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// quad is a line's corners: top left, top right, bottom right, bottom left,
// along the text.
type quad = [4][2]float32

// Detector settings, LiteParse's defaults. The threshold and merge are
// replaced by det.meta.json's when the model ships one.
const (
	detLongSide = 1600
	detShrink   = float32(0.3)
	detMinScore = float32(0.6)

	adaptMinH     = float32(14)
	adaptTargetH  = float32(22)
	adaptMaxSide  = 3200
	adaptQuantile = float32(0.25)
	adaptMinCover = float32(0.003)

	faintThresh = float32(0.1)
	faintMax    = 24

	adaptMinGain  = float32(1.15)
	adaptMinTextH = float32(6)
	displayRatio  = float32(3)
)

type detector struct {
	m             *onnx.Model
	thresh, merge float32
}

func (d *detector) detect(m *img) ([]quad, error) {
	q, _, err := d.detectFaint(m)
	return q, err
}

// detectFaint reads the page once, and again larger when its print is small.
// It returns the lines and the regions under the threshold worth reading.
func (d *detector) detectFaint(m *img) ([]quad, []quad, error) {
	boxes, scale, faint, err := d.at(m, detLongSide)
	if err != nil {
		return nil, nil, err
	}
	h, ok := smallPrintH(boxes, scale, m)
	if !ok {
		return boxes, faint, nil
	}
	side := min(int(float32(detLongSide)*adaptTargetH/h), adaptMaxSide) / 32 * 32
	side = min(side, max(m.w, m.h)) // a pass never enlarges the page
	if float32(side) < float32(detLongSide)*adaptMinGain {
		return boxes, faint, nil
	}
	fine, _, faint, err := d.at(m, side)
	if err != nil {
		return nil, nil, err
	}
	merged := mergeScales(boxes, fine, displayRatio*(h/float32(scale)))
	sortReading(merged)
	faint = slices.DeleteFunc(faint, func(f quad) bool {
		c := centre(f)
		return slices.ContainsFunc(merged, func(q quad) bool { return inside(q, c) })
	})
	return merged, faint, nil
}

// smallPrintH is the line height, at the pass's scale, that a share of the
// page's text lies under, when that is small enough to read again.
func smallPrintH(boxes []quad, scale float64, m *img) (float32, bool) {
	if len(boxes) < 8 {
		return 0, false
	}
	type hl struct{ h, l float32 }
	var hs []hl
	for _, q := range boxes {
		if h := quadH(q) * float32(scale); h >= adaptMinTextH {
			hs = append(hs, hl{h, norm(q[1][0]-q[0][0], q[1][1]-q[0][1])})
		}
	}
	if len(hs) == 0 {
		return 0, false
	}
	sort.SliceStable(hs, func(i, j int) bool { return hs[i].h < hs[j].h })
	var total, acc float32
	for _, x := range hs {
		total += x.l
	}
	h := hs[len(hs)-1].h
	for _, x := range hs {
		acc += x.l
		if acc >= adaptQuantile*total {
			h = x.h
			break
		}
	}
	if h >= adaptMinH {
		return 0, false
	}
	var cover float32
	for _, q := range boxes {
		if hq := quadH(q) * float32(scale); hq >= adaptMinTextH && hq < adaptMinH {
			x0, y0, x1, y1 := bounds(q)
			cover += float32((x1 - x0) * (y1 - y0))
		}
	}
	if cover/float32(max(m.w*m.h, 1)) < adaptMinCover {
		return 0, false
	}
	return h, true
}

// at runs the detector with the page's long side at most longSide.
func (d *detector) at(m *img, longSide int) ([]quad, float64, []quad, error) {
	bigH, bigW := float64(m.h), float64(m.w)
	s := math.Min(float64(longSide)/math.Max(bigH, bigW), 1)
	h := max(32, int(math.RoundToEven(bigH*s/32))*32)
	w := max(32, int(math.RoundToEven(bigW*s/32))*32)
	sx, sy := float64(w)/bigW, float64(h)/bigH
	small := resizeArea(m, w, h)
	x := make([]float32, 3*h*w)
	for c := range 3 {
		for i := range h * w {
			x[c*h*w+i] = float32(small.pix[i*3+c])/127.5 - 1
		}
	}
	res, err := d.m.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, 1, 3, h, w)})
	if err != nil {
		return nil, 0, nil, err
	}
	out := res["prob"]
	ph, pw := out.Shape[2], out.Shape[3]
	prob := out.F
	stride := float32(h / ph)
	mask := make([]bool, len(prob))
	for i, p := range prob {
		mask[i] = p > d.thresh
	}
	var boxes []quad
	for _, c := range cv.Components4(mask, pw, ph) {
		if len(c.Pixels) < 2 {
			continue
		}
		sum := 0.0
		for _, p := range c.Pixels {
			sum += float64(prob[p])
		}
		if float32(sum/float64(len(c.Pixels))) < detMinScore {
			continue
		}
		// the hull of the region's cells: each row's first and last
		rows := c.Y1 - c.Y0 + 1
		lo, hi := make([]int, rows), make([]int, rows)
		for i := range lo {
			lo[i] = pw
			hi[i] = -1
		}
		for _, p := range c.Pixels {
			x, y := p%pw, p/pw-c.Y0
			lo[y], hi[y] = min(lo[y], x), max(hi[y], x)
		}
		var pts [][2]float32
		for i := range rows {
			if hi[i] < 0 {
				continue
			}
			y := float32(c.Y0 + i)
			x0, x1 := float32(lo[i]), float32(hi[i])+1
			for _, p := range [][2]float32{{x0, y}, {x0, y + 1}, {x1, y}, {x1, y + 1}} {
				pts = append(pts, [2]float32{p[0] * stride, p[1] * stride})
			}
		}
		r := minAreaRect(pts)
		// line height is the side nearer vertical, not the shorter one
		turn := float32(math.Mod(float64(r.angle+90), 180))
		if turn < 0 {
			turn += 180
		}
		kernel := r.h
		if float32(math.Abs(float64(turn-90))) >= 45 {
			kernel = r.w
		}
		grow := detShrink * (kernel / (1 - 2*detShrink))
		r.w += 2 * grow
		r.h += 2 * grow
		q := boxPoints(r)
		for i := range q {
			q[i][0] = min(max(float32(float64(q[i][0])/sx), 0), float32(m.w))
			q[i][1] = min(max(float32(float64(q[i][1])/sy), 0), float32(m.h))
		}
		boxes = append(boxes, orderQuad(q))
	}
	if d.merge > 0 {
		boxes = mergeCollinear(boxes, d.merge)
	}
	sortReading(boxes)
	toImg := func(x, y int) (float32, float32) {
		return float32(float64(float32(x)*stride) / sx), float32(float64(float32(y)*stride) / sy)
	}
	return boxes, s, faintBoxes(prob, mask, pw, ph, toImg, boxes, m), nil
}

// faintBoxes are regions under the threshold that sit in a row of lines.
func faintBoxes(prob []float32, mask []bool, pw, ph int, toImg func(x, y int) (float32, float32), boxes []quad, m *img) []quad {
	const pad = float32(0.35)
	type box struct{ x0, y0, x1, y1 float32 }
	var lines, rows []box
	for _, q := range boxes {
		x0, y0, x1, y1 := bounds(q)
		b := box{x0, y0, x1, y1}
		lines = append(lines, b)
		if abs32(q[1][1]-q[0][1]) <= 0.1*(x1-x0) {
			rows = append(rows, b)
		}
	}
	if len(rows) == 0 {
		return nil
	}
	weak := make([]bool, len(prob))
	for i, p := range prob {
		weak[i] = p > faintThresh
	}
	type cand struct {
		peak float32
		q    quad
	}
	var cands []cand
	for _, c := range cv.Components4(weak, pw, ph) {
		inLine := slices.ContainsFunc(c.Pixels, func(p int) bool {
			if !mask[p] {
				return false
			}
			x, y := p%pw, p/pw
			px, py := toImg(x, y)
			qx, qy := toImg(x+1, y+1)
			cx, cy := (px+qx)/2, (py+qy)/2
			return slices.ContainsFunc(lines, func(l box) bool { return cx >= l.x0 && cx <= l.x1 && cy >= l.y0 && cy <= l.y1 })
		})
		if inLine {
			continue
		}
		x0, y0 := toImg(c.X0, c.Y0)
		x1, y1 := toImg(c.X1+1, c.Y1+1)
		cy := (y0 + y1) / 2
		// the row: a level line whose middle half holds the region's centre
		var row *box
		var near float32
		for i, r := range rows {
			h := r.y1 - r.y0
			if cy < r.y0+float32(0.25*h) || cy > r.y1-float32(0.25*h) {
				continue
			}
			if d := abs32(r.y0 + r.y1 - float32(2*cy)); row == nil || d < near {
				row, near = &rows[i], d
			}
		}
		if row == nil {
			continue
		}
		h := row.y1 - row.y0
		if y1-y0 > 0.8*h || x1-x0 > 1.5*h {
			continue
		}
		bx0, bx1 := max(x0-float32(pad*h), 0), min(x1+float32(pad*h), float32(m.w))
		by0, by1 := max(row.y0, 0), min(row.y1, float32(m.h))
		area := (bx1 - bx0) * (by1 - by0)
		if slices.ContainsFunc(lines, func(l box) bool {
			ix := max(min(bx1, l.x1)-max(bx0, l.x0), 0)
			iy := max(min(by1, l.y1)-max(by0, l.y0), 0)
			return ix*iy > float32(0.2*area)
		}) {
			continue
		}
		var peak float32
		for _, p := range c.Pixels {
			peak = max(peak, prob[p])
		}
		cands = append(cands, cand{peak, quad{{bx0, by0}, {bx1, by0}, {bx1, by1}, {bx0, by1}}})
	}
	sort.SliceStable(cands, func(i, j int) bool { return cands[i].peak > cands[j].peak })
	var out []quad
	for _, c := range cands[:min(len(cands), faintMax)] {
		out = append(out, c.q)
	}
	return out
}

func sortReading(boxes []quad) {
	key := func(q quad) (float64, float32) {
		x0, y0, _, _ := bounds(q)
		return math.RoundToEven(float64(y0) / 8), x0
	}
	sort.SliceStable(boxes, func(i, j int) bool {
		a, ax := key(boxes[i])
		b, bx := key(boxes[j])
		return a < b || a == b && ax < bx
	})
}

// mergeScales takes the fine pass's lines, and keeps the coarse ones for
// large type that the fine pass broke up or missed.
func mergeScales(coarse, fine []quad, displayH float32) []quad {
	const sameLineH, missed, blob, whole = float32(0.6), float32(0.2), float32(0.4), float32(0.8)
	drop := make([]bool, len(fine))
	var kept []quad
	for _, b := range coarse {
		if quadH(b) < displayH {
			continue
		}
		bx0, by0, bx1, by1 := bounds(b)
		area := max((bx1-bx0)*(by1-by0), 1)
		var covered float32
		for _, f := range fine {
			x0, y0, x1, y1 := bounds(f)
			covered += float32(max(min(x1, bx1)-max(x0, bx0), 0) * max(min(y1, by1)-max(y0, by0), 0))
		}
		if covered < float32(missed*area) {
			kept = append(kept, b)
			continue
		}
		var pieces []int
		var lower, span float32
		for i, f := range fine {
			if drop[i] || !inside(b, centre(f)) {
				continue
			}
			x0, y0, x1, y1 := bounds(f)
			if quadH(f) >= float32(sameLineH*quadH(b)) {
				pieces = append(pieces, i)
				span = max(span, x1-x0)
			} else {
				lower += float32((x1 - x0) * (y1 - y0))
			}
		}
		if len(pieces) == 0 || lower >= float32(blob*area) {
			continue
		}
		if len(pieces) >= 2 || span < float32(whole*(bx1-bx0)) {
			kept = append(kept, b)
			for _, i := range pieces {
				drop[i] = true
			}
		}
	}
	for i, f := range fine {
		if !drop[i] {
			kept = append(kept, f)
		}
	}
	return kept
}

func abs32(v float32) float32 { return float32(math.Abs(float64(v))) }

func norm(x, y float32) float32 { return float32(math.Sqrt(float64(float32(x*x) + float32(y*y)))) }

func quadH(q quad) float32 { return norm(q[3][0]-q[0][0], q[3][1]-q[0][1]) }

func centre(q quad) [2]float32 {
	return [2]float32{(q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4}
}

func bounds(q quad) (x0, y0, x1, y1 float32) {
	x0, y0, x1, y1 = q[0][0], q[0][1], q[0][0], q[0][1]
	for _, p := range q[1:] {
		x0, y0, x1, y1 = min(x0, p[0]), min(y0, p[1]), max(x1, p[0]), max(y1, p[1])
	}
	return
}

func inside(q quad, p [2]float32) bool {
	x0, y0, x1, y1 := bounds(q)
	return p[0] >= x0 && p[0] <= x1 && p[1] >= y0 && p[1] <= y1
}

// orderQuad puts a rectangle's corners in reading order.
func orderQuad(q quad) quad {
	c := centre(q)
	e1x, e1y := q[1][0]-q[0][0], q[1][1]-q[0][1]
	e2x, e2y := q[2][0]-q[1][0], q[2][1]-q[1][1]
	lx, ly, shx, shy := e1x, e1y, e2x, e2y
	if norm(e1x, e1y) < norm(e2x, e2y) {
		lx, ly, shx, shy = e2x, e2y, e1x, e1y
	}
	// a near-square box has no long axis to trust: read it level
	ux, uy := lx, ly
	if norm(lx, ly) < float32(1.5*norm(shx, shy)) && abs32(shx) > abs32(lx) {
		ux, uy = shx, shy
	}
	n := norm(ux, uy) + 1e-6
	ux, uy = ux/n, uy/n
	if ux < 0 {
		ux, uy = -ux, -uy
	}
	vx, vy := -uy, ux
	var a, b [4]float32
	for i, p := range q {
		a[i] = float32((p[0]-c[0])*ux) + float32((p[1]-c[1])*uy)
		b[i] = float32((p[0]-c[0])*vx) + float32((p[1]-c[1])*vy)
	}
	pick := func(f func(i int) float32, most bool) int {
		best := 0
		for i := 1; i < 4; i++ {
			if most && f(i) > f(best) || !most && f(i) < f(best) {
				best = i
			}
		}
		return best
	}
	sum := func(i int) float32 { return a[i] + b[i] }
	diff := func(i int) float32 { return a[i] - b[i] }
	return quad{q[pick(sum, false)], q[pick(diff, true)], q[pick(sum, true)], q[pick(diff, false)]}
}

// mergeCollinear joins boxes that are pieces of one line, at most gap line
// heights apart.
func mergeCollinear(boxes []quad, gap float32) []quad {
	const maxTilt, maxPerp, minHRatio, maxDangle = float32(0.35), float32(0.35), float32(0.6), float32(0.07)
	n := len(boxes)
	if n < 2 {
		return boxes
	}
	c := make([][2]float32, n)
	u := make([][2]float32, n)
	length, hgt := make([]float32, n), make([]float32, n)
	flat := make([]bool, n)
	for i, q := range boxes {
		c[i] = centre(q)
		dx, dy := q[1][0]-q[0][0], q[1][1]-q[0][1]
		l := max(norm(dx, dy), 1e-3)
		u[i] = [2]float32{dx / l, dy / l}
		length[i] = l
		hgt[i] = max(quadH(q), 1e-3)
		flat[i] = abs32(u[i][1]) <= maxTilt && l >= 0.5*hgt[i]
	}
	cosMin := 1 - maxDangle*maxDangle/2
	right := make([]int, n)
	leftG := make([]float32, n)
	left := make([]int, n)
	for i := range n {
		leftG[i], left[i] = float32(math.Inf(1)), -1
	}
	for a := range n {
		bestG, best := float32(math.Inf(1)), -1
		if flat[a] {
			for b := range n {
				if a == b || !flat[b] {
					continue
				}
				dx, dy := c[b][0]-c[a][0], c[b][1]-c[a][1]
				along := float32(dx*u[a][0]) + float32(dy*u[a][1])
				perp := abs32(float32(dx*-u[a][1]) + float32(dy*u[a][0]))
				hm := (hgt[a] + hgt[b]) / 2
				g := along - (length[a]+length[b])/2
				ok := along > 0 &&
					min(hgt[a], hgt[b])/max(hgt[a], hgt[b]) >= minHRatio &&
					abs32(float32(u[a][0]*u[b][0])+float32(u[a][1]*u[b][1])) >= cosMin &&
					perp <= float32(maxPerp*hm) &&
					g <= float32(gap*hm) &&
					g >= float32(-0.5*min(length[a], length[b]))
				if !ok {
					continue
				}
				if g < bestG {
					bestG, best = g, b
				}
				if g < leftG[b] {
					leftG[b], left[b] = g, a
				}
			}
		}
		right[a] = best
	}
	next := make([]int, n)
	hasPrev := make([]bool, n)
	for a := range n {
		next[a] = -1
		if b := right[a]; b >= 0 && left[b] == a {
			next[a], hasPrev[b] = b, true
		}
	}
	var out []quad
	seen := make([]bool, n)
	for a := range n {
		if hasPrev[a] || seen[a] {
			continue
		}
		chain := []int{a}
		seen[a] = true
		for {
			nx := next[chain[len(chain)-1]]
			if nx < 0 || seen[nx] {
				break
			}
			chain = append(chain, nx)
			seen[nx] = true
		}
		if len(chain) == 1 {
			out = append(out, boxes[a])
			continue
		}
		var pts [][2]float32
		k := chain[0]
		for _, i := range chain {
			pts = append(pts, boxes[i][:]...)
			if length[i] > length[k] {
				k = i
			}
		}
		var cx, cy float32
		for _, p := range pts {
			cx += p[0]
		}
		for _, p := range pts {
			cy += p[1]
		}
		cx, cy = cx/float32(len(pts)), cy/float32(len(pts))
		ux, uy := u[k][0], u[k][1]
		vx, vy := -uy, ux
		inf := float32(math.Inf(1))
		a0, a1, b0, b1 := inf, -inf, inf, -inf
		for _, p := range pts {
			dx, dy := p[0]-cx, p[1]-cy
			pa := float32(dx*ux) + float32(dy*uy)
			pb := float32(dx*vx) + float32(dy*vy)
			a0, a1, b0, b1 = min(a0, pa), max(a1, pa), min(b0, pb), max(b1, pb)
		}
		at := func(s, t float32) [2]float32 {
			return [2]float32{cx + float32(ux*s) + float32(vx*t), cy + float32(uy*s) + float32(vy*t)}
		}
		out = append(out, orderQuad(quad{at(a0, b0), at(a1, b0), at(a1, b1), at(a0, b1)}))
	}
	for i := range n {
		if !seen[i] {
			out = append(out, boxes[i])
		}
	}
	return out
}

type rotRect struct{ cx, cy, w, h, angle float32 }

// minAreaRect is the smallest rectangle around the points.
func minAreaRect(in [][2]float32) rotRect {
	p := make([][2]float64, len(in))
	for i, q := range in {
		p[i] = [2]float64{float64(q[0]), float64(q[1])}
	}
	sort.Slice(p, func(i, j int) bool { return p[i][0] < p[j][0] || p[i][0] == p[j][0] && p[i][1] < p[j][1] })
	p = slices.Compact(p)
	point := rotRect{cx: float32(p[0][0]), cy: float32(p[0][1])}
	if len(p) == 1 {
		return point
	}
	cross := func(o, a, b [2]float64) float64 {
		return float64((a[0]-o[0])*(b[1]-o[1])) - float64((a[1]-o[1])*(b[0]-o[0]))
	}
	var hull [][2]float64
	for _, q := range p {
		for len(hull) >= 2 && cross(hull[len(hull)-2], hull[len(hull)-1], q) <= 0 {
			hull = hull[:len(hull)-1]
		}
		hull = append(hull, q)
	}
	lower := len(hull) + 1
	for i := len(p) - 2; i >= 0; i-- {
		for len(hull) >= lower && cross(hull[len(hull)-2], hull[len(hull)-1], p[i]) <= 0 {
			hull = hull[:len(hull)-1]
		}
		hull = append(hull, p[i])
	}
	hull = hull[:len(hull)-1]
	best, bestArea, found := point, 0.0, false
	for i := range hull {
		a, b := hull[i], hull[(i+1)%len(hull)]
		dx, dy := b[0]-a[0], b[1]-a[1]
		l := math.Hypot(dx, dy)
		if l == 0 {
			continue
		}
		ux, uy := dx/l, dy/l
		vx, vy := -uy, ux
		u0, u1, v0, v1 := math.Inf(1), math.Inf(-1), math.Inf(1), math.Inf(-1)
		for _, q := range hull {
			pu := float64(q[0]*ux) + float64(q[1]*uy)
			pv := float64(q[0]*vx) + float64(q[1]*vy)
			u0, u1, v0, v1 = math.Min(u0, pu), math.Max(u1, pu), math.Min(v0, pv), math.Max(v1, pv)
		}
		area := (u1 - u0) * (v1 - v0)
		if !found || area < bestArea {
			cu, cv := (u0+u1)/2, (v0+v1)/2
			best = rotRect{
				cx: float32(float64(cu*ux) + float64(cv*vx)), cy: float32(float64(cu*uy) + float64(cv*vy)),
				w: float32(u1 - u0), h: float32(v1 - v0),
				angle: float32(math.Atan2(uy, ux) * 180 / math.Pi),
			}
			bestArea, found = area, true
		}
	}
	return best
}

func boxPoints(r rotRect) quad {
	a := float64(r.angle) * math.Pi / 180
	b, c := float32(math.Cos(a)*0.5), float32(math.Sin(a)*0.5)
	p0 := [2]float32{r.cx - float32(c*r.h) - float32(b*r.w), r.cy + float32(b*r.h) - float32(c*r.w)}
	p1 := [2]float32{r.cx + float32(c*r.h) - float32(b*r.w), r.cy - float32(b*r.h) - float32(c*r.w)}
	return quad{p0, p1, {2*r.cx - p0[0], 2*r.cy - p0[1]}, {2*r.cx - p1[0], 2*r.cy - p1[1]}}
}
