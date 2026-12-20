package pleias

// Ported from Pleias-OCR pleias_ocr/_vendor/tablefmt.py (MIT): a full
// rows x columns grid from rel2's row, column and cell groups. Python's
// iteration orders are kept where they decide results.

import (
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

const extCover = 0.6

type gridCell struct {
	Row, Col, RowSpan, ColSpan int
	Text                       string // visual lines joined by \n
	Lines                      []int  // positions in rel2 order
	BBox                       ocr.Rect
	Header, Empty              bool
}

type grid struct {
	NRows, NCols, HeaderRows int
	Cells                    []gridCell
	OK                       bool
}

type box = [4]float64

type tcell struct {
	mem            []int
	pos            map[[2]int]bool
	r0, r1, c0, c1 int
	box            box
}

func (c *tcell) a0(axis int) *int {
	if axis == 0 {
		return &c.c0
	}
	return &c.r0
}
func (c *tcell) a1(axis int) *int {
	if axis == 0 {
		return &c.c1
	}
	return &c.r1
}

// box index of the low / high edge along an axis (0: x, 1: y)
func loI(axis int) int { return axis }
func hiI(axis int) int { return axis + 2 }

func median(v []float64) float64 { return medianF(v) }

func pct(v []float64, q float64) float64 {
	s := sortedF(v)
	n := len(s)
	return s[min(n-1, max(0, int(math.RoundToEven(q*float64(n-1)))))]
}

// keys lists the distinct group keys of idx in first-appearance order.
func keys(idx []int, key map[int]string) []string {
	seen := map[string]bool{}
	var out []string
	for _, i := range idx {
		if !seen[key[i]] {
			seen[key[i]] = true
			out = append(out, key[i])
		}
	}
	return out
}

func copyKey(key map[int]string) map[int]string {
	out := make(map[int]string, len(key))
	for k, v := range key {
		out[k] = v
	}
	return out
}

// split is _split: a row (axis 1) or column (axis 0) group holding two
// cells that share an other-axis group and are disjoint along this axis is
// cut into sub-bands.
func split(idx []int, key, other map[int]string, B []box, cellg map[int]int, axis int) map[int]string {
	lo, hi := loI(axis), hiI(axis)
	nw := copyKey(key)
	type cb struct {
		lo, hi float64
		other  map[string]bool
		ii     []int
	}
	for _, g := range keys(idx, key) {
		var ks []int
		cbs := map[int]*cb{}
		for _, i := range idx {
			if key[i] != g {
				continue
			}
			b := B[i]
			c, ok := cbs[cellg[i]]
			if !ok {
				c = &cb{lo: b[lo], hi: b[hi], other: map[string]bool{}}
				cbs[cellg[i]] = c
				ks = append(ks, cellg[i])
			}
			c.lo, c.hi = math.Min(c.lo, b[lo]), math.Max(c.hi, b[hi])
			c.other[other[i]] = true
			c.ii = append(c.ii, i)
		}
		st := map[int]bool{}
		for a := range ks {
			for b := a + 1; b < len(ks); b++ {
				A, Bc := cbs[ks[a]], cbs[ks[b]]
				share := false
				for o := range A.other {
					if Bc.other[o] {
						share = true
						break
					}
				}
				if share && math.Min(A.hi, Bc.hi)-math.Max(A.lo, Bc.lo) < .3*math.Min(A.hi-A.lo, Bc.hi-Bc.lo) {
					st[ks[a]], st[ks[b]] = true, true
				}
			}
		}
		if len(st) == 0 {
			continue
		}
		var iv [][2]float64
		for k := range st {
			iv = append(iv, [2]float64{cbs[k].lo, cbs[k].hi})
		}
		sort.Slice(iv, func(a, b int) bool {
			if iv[a][0] != iv[b][0] {
				return iv[a][0] < iv[b][0]
			}
			return iv[a][1] < iv[b][1]
		})
		var sub [][2]float64
		for _, v := range iv {
			if n := len(sub); n > 0 && sub[n-1][1]-v[0] >= .3*math.Min(v[1]-v[0], sub[n-1][1]-sub[n-1][0]) {
				sub[n-1][1] = math.Max(sub[n-1][1], v[1])
			} else {
				sub = append(sub, v)
			}
		}
		if len(sub) < 2 {
			continue
		}
		for _, k := range ks {
			c := cbs[k]
			p := c.lo + math.Min(c.hi-c.lo, sub[0][1]-sub[0][0])*.25
			best, bd := 0, math.Inf(1)
			for j, s := range sub {
				d := 0.0
				if !(s[0] <= p && p <= s[1]) {
					d = math.Min(math.Abs(p-s[0]), math.Abs(p-s[1]))
				}
				if d < bd {
					best, bd = j, d
				}
			}
			for _, i := range c.ii {
				nw[i] = g + "/" + strconv.Itoa(best)
			}
		}
	}
	return nw
}

// dissolve is _dissolve: a group of at most 2 cells, each centred inside
// the core extent of another group of 3 or more cells, joins that group.
func dissolve(idx []int, key map[int]string, B []box, cellg map[int]int, axis int) map[int]string {
	lo, hi := loI(axis), hiI(axis)
	type cc struct {
		lo, hi float64
		ii     []int
	}
	type ck struct {
		g string
		c int
	}
	cells := map[ck]*cc{}
	var order []ck
	for _, i := range idx {
		b := B[i]
		k := ck{key[i], cellg[i]}
		c, ok := cells[k]
		if !ok {
			c = &cc{lo: b[lo], hi: b[hi]}
			cells[k] = c
			order = append(order, k)
		}
		c.lo, c.hi = math.Min(c.lo, b[lo]), math.Max(c.hi, b[hi])
		c.ii = append(c.ii, i)
	}
	byg := map[string][]*cc{}
	var gs []string
	for _, k := range order {
		if _, ok := byg[k.g]; !ok {
			gs = append(gs, k.g)
		}
		byg[k.g] = append(byg[k.g], cells[k])
	}
	type core struct {
		g    string
		a, b float64
	}
	var cores []core
	for _, g := range gs {
		cs := byg[g]
		if len(cs) < 3 {
			continue
		}
		var a, b []float64
		for _, c := range cs {
			a, b = append(a, c.lo), append(b, c.hi)
		}
		cores = append(cores, core{g, median(a), median(b)})
	}
	nw := copyKey(key)
	for _, g := range gs {
		cs := byg[g]
		if len(cs) > 2 {
			continue
		}
		tgt := make([]string, len(cs))
		ok := true
		for n, c := range cs {
			m := (c.lo + c.hi) / 2
			found := false
			for _, co := range cores {
				if co.g != g && co.a <= m && m <= co.b {
					tgt[n], found = co.g, true
					break
				}
			}
			if !found {
				ok = false
				break
			}
		}
		if !ok {
			continue
		}
		for n, c := range cs {
			for _, i := range c.ii {
				nw[i] = tgt[n]
			}
		}
	}
	return nw
}

// deskew is _deskew: a small, consistent rotation (camera capture) is
// undone by shifting each box.
func deskew(B []box, idx []int, rowg map[int]string) []box {
	var hs []float64
	for _, i := range idx {
		hs = append(hs, B[i][3]-B[i][1])
	}
	lh := median(hs)
	if lh == 0 {
		lh = 1
	}
	var sl []float64
	for _, g := range keys(idx, rowg) {
		var xs, ys []float64
		for _, i := range idx {
			if rowg[i] == g {
				xs = append(xs, (B[i][0]+B[i][2])/2)
				ys = append(ys, (B[i][1]+B[i][3])/2)
			}
		}
		if len(xs) < 3 {
			continue
		}
		var mx, my float64
		for k := range xs {
			mx += xs[k]
			my += ys[k]
		}
		mx, my = mx/float64(len(xs)), my/float64(len(xs))
		var vx, cov float64
		for k := range xs {
			vx += (xs[k] - mx) * (xs[k] - mx)
			cov += (xs[k] - mx) * (ys[k] - my)
		}
		if vx > (2*lh)*(2*lh)*float64(len(xs)) {
			sl = append(sl, cov/vx)
		}
	}
	if len(sl) < 3 {
		return B
	}
	s := median(sl)
	agree := 0
	for _, v := range sl {
		if math.Abs(v-s) < math.Max(.01, .3*math.Abs(s)) {
			agree++
		}
	}
	if math.Abs(s) < .01 || float64(agree) < .6*float64(len(sl)) {
		return B
	}
	out := append([]box(nil), B...)
	for _, i := range idx {
		b := B[i]
		cx, cy := (b[0]+b[2])/2, (b[1]+b[3])/2
		dx, dy := s*cy, -s*cx
		out[i] = box{b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy}
	}
	return out
}

func maxZeroRun(prof []float64, thr float64) int {
	mx, cur := 0, 0
	for _, v := range prof {
		if v <= thr {
			cur++
			mx = max(mx, cur)
		} else {
			cur = 0
		}
	}
	return mx
}

type ruleMap struct {
	m    []uint8
	w, h int
}

// profile is hr[y0:y1, x0:x1].max(axis=0) after Python's int() truncation
// and clamping; ok is false when the strip is empty.
func (r ruleMap) profile(x0, x1, y0, y1 float64) ([]float64, bool) {
	ix0, ix1 := max(0, int(x0)), min(r.w, int(x1))
	iy0, iy1 := max(0, int(y0)), min(r.h, int(y1))
	if ix1 <= ix0 || iy1 <= iy0 {
		return nil, false
	}
	p := make([]float64, ix1-ix0)
	for x := ix0; x < ix1; x++ {
		for y := iy0; y < iy1; y++ {
			if r.m[y*r.w+x] != 0 {
				p[x-ix0] = 1
				break
			}
		}
	}
	return p, true
}

func mean(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

func (r ruleMap) hasCmidrule(x0, x1, y0, y1 float64) bool {
	if r.m == nil || y1 <= y0 || x1 <= x0 {
		return false
	}
	if min(r.w, int(x1))-max(0, int(x0)) < 4 {
		return false
	}
	p, ok := r.profile(x0, x1, y0, y1)
	return ok && mean(p) >= 0.85 && maxZeroRun(p, 0.35) <= 3
}

func (r ruleMap) isFullRule(XE [][2]float64, NC int, y0, y1 float64) bool {
	if r.m == nil || y1 <= y0 || NC < 2 {
		return false
	}
	x0, x1 := XE[1][0], XE[NC-1][1]
	if min(r.w, int(x1))-max(0, int(x0)) < 20 {
		return false
	}
	p, ok := r.profile(x0, x1, y0, y1)
	return ok && mean(p) >= 0.92 && maxZeroRun(p, 0.35) <= 4
}

// cellText is _text: lines of a cell grouped into visual lines (vertical
// overlap over 50%), joined by spaces, visual lines by \n.
func cellText(ls []pline, B []box, mem []int) string {
	ord := append([]int(nil), mem...)
	sort.SliceStable(ord, func(a, b int) bool {
		ca, cb := (B[ord[a]][1]+B[ord[a]][3])/2, (B[ord[b]][1]+B[ord[b]][3])/2
		if ca != cb {
			return ca < cb
		}
		return B[ord[a]][0] < B[ord[b]][0]
	})
	type vl struct {
		ii     []int
		y0, y1 float64
	}
	var vis []*vl
	for _, i := range ord {
		b := B[i]
		if n := len(vis); n > 0 {
			v := vis[n-1]
			y0, y1 := math.Max(b[1], v.y0), math.Min(b[3], v.y1)
			if y1-y0 > .5*math.Max(1, math.Min(b[3]-b[1], v.y1-v.y0)) {
				v.ii = append(v.ii, i)
				v.y0, v.y1 = math.Min(v.y0, b[1]), math.Max(v.y1, b[3])
				continue
			}
		}
		vis = append(vis, &vl{[]int{i}, b[1], b[3]})
	}
	var out []string
	for _, v := range vis {
		sort.SliceStable(v.ii, func(a, b int) bool { return B[v.ii[a]][0] < B[v.ii[b]][0] })
		var parts []string
		for _, i := range v.ii {
			parts = append(parts, strings.TrimSpace(ls[i].Text))
		}
		if t := strings.Join(strings.Fields(strings.Join(parts, " ")), " "); t != "" {
			out = append(out, t)
		}
	}
	return strings.Join(out, "\n")
}

// build is tablefmt.build. hr is the horizontal rule map (w x h).
func build(ls []pline, t tableIn, hrm []uint8, w, h int) *grid {
	idx := t.Idx
	if len(idx) == 0 {
		return nil
	}
	hr := ruleMap{hrm, w, h}
	orig := make([]box, len(ls))
	for i, l := range ls {
		orig[i] = box{l.BBox.X0, l.BBox.Y0, l.BBox.X1, l.BBox.Y1}
	}
	toKey := func(m map[int]int) map[int]string {
		out := map[int]string{}
		for _, i := range idx {
			out[i] = strconv.Itoa(m[i])
		}
		return out
	}
	rowg, colg := toKey(t.RowG), toKey(t.ColG)
	B := deskew(orig, idx, rowg)
	rowg = split(idx, rowg, colg, B, t.CellG, 1)
	colg = split(idx, colg, rowg, B, t.CellG, 0)
	rowg = split(idx, rowg, colg, B, t.CellG, 1)
	colg = dissolve(idx, colg, B, t.CellG, 0)
	rowg = dissolve(idx, rowg, B, t.CellG, 1)

	bandOrder := func(key map[int]string, e int) map[string]int {
		ks := keys(idx, key)
		minE := map[string]float64{}
		for _, i := range idx {
			if v, ok := minE[key[i]]; !ok || B[i][e] < v {
				minE[key[i]] = B[i][e]
			}
		}
		sort.SliceStable(ks, func(a, b int) bool { return minE[ks[a]] < minE[ks[b]] })
		out := map[string]int{}
		for k, g := range ks {
			out[g] = k
		}
		return out
	}
	ri, ki := bandOrder(rowg, 1), bandOrder(colg, 0)
	NR, NC := len(ri), len(ki)
	var hs []float64
	for _, i := range idx {
		hs = append(hs, B[i][3]-B[i][1])
	}
	lh := median(hs)
	if lh == 0 {
		lh = 1
	}
	tol := .15 * lh

	// cells from cell groups, in first-appearance order
	var cells []*tcell
	byCell := map[int]*tcell{}
	for _, i := range idx {
		c, ok := byCell[t.CellG[i]]
		if !ok {
			c = &tcell{pos: map[[2]int]bool{}}
			byCell[t.CellG[i]] = c
			cells = append(cells, c)
		}
		c.mem = append(c.mem, i)
	}
	for _, c := range cells {
		c.r0, c.c0 = math.MaxInt, math.MaxInt
		c.box = box{math.Inf(1), math.Inf(1), math.Inf(-1), math.Inf(-1)}
		for _, i := range c.mem {
			r, k := ri[rowg[i]], ki[colg[i]]
			c.pos[[2]int{r, k}] = true
			c.r0, c.r1, c.c0, c.c1 = min(c.r0, r), max(c.r1, r), min(c.c0, k), max(c.c1, k)
			c.box = box{math.Min(c.box[0], B[i][0]), math.Min(c.box[1], B[i][1]), math.Max(c.box[2], B[i][2]), math.Max(c.box[3], B[i][3])}
		}
	}

	// primary placement, smallest first
	occ := map[[2]int]*tcell{}
	rect := func(r0, r1, c0, c1 int) [][2]int {
		var out [][2]int
		for r := r0; r <= r1; r++ {
			for k := c0; k <= c1; k++ {
				out = append(out, [2]int{r, k})
			}
		}
		return out
	}
	anyOcc := func(ps [][2]int) bool {
		for _, p := range ps {
			if occ[p] != nil {
				return true
			}
		}
		return false
	}
	fill := func(ps [][2]int, c *tcell) {
		for _, p := range ps {
			occ[p] = c
		}
	}
	ord := append([]*tcell(nil), cells...)
	sort.SliceStable(ord, func(a, b int) bool {
		A, Bc := ord[a], ord[b]
		sa, sb := (A.r1-A.r0+1)*(A.c1-A.c0+1), (Bc.r1-Bc.r0+1)*(Bc.c1-Bc.c0+1)
		if sa != sb {
			return sa < sb
		}
		if A.box[1] != Bc.box[1] {
			return A.box[1] < Bc.box[1]
		}
		return A.box[0] < Bc.box[0]
	})
	var placed []*tcell
	for _, c := range ord {
		rc := rect(c.r0, c.r1, c.c0, c.c1)
		if anyOcc(rc) {
			var pos [][2]int
			for p := range c.pos {
				pos = append(pos, p)
			}
			sort.Slice(pos, func(a, b int) bool {
				if pos[a][0] != pos[b][0] {
					return pos[a][0] < pos[b][0]
				}
				return pos[a][1] < pos[b][1]
			})
			var free [][2]int
			for _, p := range pos {
				if occ[p] == nil {
					free = append(free, p)
				}
			}
			if len(free) == 0 { // its lines join the occupant
				o := occ[pos[0]]
				o.mem = append(o.mem, c.mem...)
				o.box = box{math.Min(o.box[0], c.box[0]), math.Min(o.box[1], c.box[1]), math.Max(o.box[2], c.box[2]), math.Max(o.box[3], c.box[3])}
				continue
			}
			r0, r1, c0, c1 := math.MaxInt, -1, math.MaxInt, -1
			for _, p := range free {
				r0, r1, c0, c1 = min(r0, p[0]), max(r1, p[0]), min(c0, p[1]), max(c1, p[1])
			}
			rc = rect(r0, r1, c0, c1)
			if anyOcc(rc) {
				r0, c0 = free[0][0], free[0][1]
				r1, c1 = r0, c0
				rc = [][2]int{free[0]}
			}
			c.r0, c.r1, c.c0, c.c1 = r0, r1, c0, c1
		}
		fill(rc, c)
		placed = append(placed, c)
	}
	cells = placed

	// band extents from single-band cells, robust percentiles
	extents := func(axis int) [][2]float64 {
		n := NC
		if axis == 1 {
			n = NR
		}
		lo, hi := loI(axis), hiI(axis)
		cen := make([]*float64, n)
		for k := 0; k < n; k++ {
			var m []*tcell
			for _, c := range cells {
				if *c.a0(axis) == k && *c.a1(axis) == k {
					m = append(m, c)
				}
			}
			if len(m) == 0 {
				for _, c := range cells {
					if *c.a0(axis) == k {
						m = append(m, c)
					}
				}
			}
			if len(m) > 0 {
				var v []float64
				for _, c := range m {
					v = append(v, (c.box[lo]+c.box[hi])/2)
				}
				x := median(v)
				cen[k] = &x
			}
		}
		ext := make([]*[2]float64, n)
		for k := 0; k < n; k++ {
			var m, m2 []*tcell
			for _, c := range cells {
				if *c.a0(axis) == k && *c.a1(axis) == k {
					m = append(m, c)
				}
			}
			for _, c := range m {
				if k+1 < n && cen[k+1] != nil && c.box[hi] > *cen[k+1] {
					continue
				}
				if k > 0 && cen[k-1] != nil && c.box[lo] < *cen[k-1] {
					continue
				}
				m2 = append(m2, c)
			}
			if len(m2) > 0 {
				m = m2
			}
			if len(m) == 0 {
				for _, c := range cells {
					if *c.a0(axis) == k {
						m = append(m, c)
					}
				}
			}
			if len(m) == 0 {
				continue
			}
			var los, his []float64
			for _, c := range m {
				los, his = append(los, c.box[lo]), append(his, c.box[hi])
			}
			ql, qh := 0.0, 1.0
			if len(m) >= 5 {
				ql, qh = .2, .8
			}
			ext[k] = &[2]float64{pct(los, ql), pct(his, qh)}
		}
		for k := 0; k < n; k++ { // band with no own cell: between its neighbours
			if ext[k] != nil {
				continue
			}
			var l, r *float64
			for j := k - 1; j >= 0; j-- {
				if ext[j] != nil {
					v := ext[j][1]
					l = &v
					break
				}
			}
			for j := k + 1; j < n; j++ {
				if ext[j] != nil {
					v := ext[j][0]
					r = &v
					break
				}
			}
			var lv, rv float64
			switch {
			case l != nil:
				lv = *l
			case r != nil:
				lv = *r - lh
			}
			if r != nil {
				rv = *r
			} else {
				rv = lv + lh
			}
			ext[k] = &[2]float64{lv, math.Max(rv, lv+1)}
		}
		out := make([][2]float64, n)
		for k := range out {
			out[k] = *ext[k]
		}
		return out
	}
	XE, YE := extents(0), extents(1)
	slots := func(E [][2]float64) [][2]float64 {
		n := len(E)
		out := make([][2]float64, n)
		for k := range E {
			out[k] = E[k]
			if k > 0 {
				out[k][0] = (E[k-1][1] + E[k][0]) / 2
			}
			if k+1 < n {
				out[k][1] = (E[k][1] + E[k+1][0]) / 2
			}
		}
		return out
	}
	XS, YS := slots(XE), slots(YE)
	free := func(strip [][2]int, me *tcell) bool {
		for _, p := range strip {
			if o := occ[p]; o != nil && o != me {
				return false
			}
		}
		return true
	}
	allFree := func(strip [][2]int) bool { return !anyOcc(strip) }
	hd := func(c *tcell) bool {
		n := 0
		for _, i := range c.mem {
			if t.Head[i] {
				n++
			}
		}
		return n*2 >= len(c.mem)
	}
	anchored := func(r int) []*tcell {
		var a []*tcell
		for _, c := range cells {
			if c.r0 == r {
				a = append(a, c)
			}
		}
		return a
	}

	// header rows: leading rows where most anchored cells are header
	hrows := 0
	for r := 0; r < NR; r++ {
		a := anchored(r)
		n := 0
		for _, c := range a {
			if hd(c) {
				n++
			}
		}
		if len(a) > 0 && n*2 > len(a) {
			hrows = r + 1
		} else {
			break
		}
	}
	H := hrows
	for _, c := range cells {
		if c.r0 < hrows {
			H = max(H, c.r1+1)
		}
	}
	hrows = H

	colStrip := func(c *tcell, j int) [][2]int { return rect(c.r0, c.r1, j, j) }
	rowStrip := func(c *tcell, j int) [][2]int { return rect(j, j, c.c0, c.c1) }

	// learned full-width band rows (cspan == 2)
	if NC >= 2 {
		for r := 0; r < NR; r++ {
			a := anchored(r)
			if len(a) != 1 || a[0].r1 != r {
				continue
			}
			c := a[0]
			if !free(rect(r, r, 0, NC-1), c) {
				continue
			}
			for _, i := range c.mem {
				if t.CSpan[i] == 2 {
					c.c0, c.c1 = 0, NC-1
					fill(rect(r, r, 0, NC-1), c)
					break
				}
			}
		}
	}

	learnedCS := func(c *tcell) bool {
		for _, i := range c.mem {
			if t.CSpan[i] >= 1 {
				return true
			}
		}
		return false
	}
	byArea := append([]*tcell(nil), cells...)
	sort.SliceStable(byArea, func(a, b int) bool {
		A, Bc := byArea[a], byArea[b]
		return (A.box[2]-A.box[0])*(A.box[3]-A.box[1]) > (Bc.box[2]-Bc.box[0])*(Bc.box[3]-Bc.box[1])
	})
	for _, c := range byArea {
		for axis := 0; axis < 2; axis++ {
			E, S := XE, XS
			n := NC
			if axis == 1 {
				E, S, n = YE, YS, NR
			}
			lo, hi := loI(axis), hiI(axis)
			a0, a1 := c.a0(axis), c.a1(axis)
			strip := func(j int) [][2]int {
				if axis == 0 {
					return colStrip(c, j)
				}
				return rowStrip(c, j)
			}
			cc := (c.box[lo] + c.box[hi]) / 2
			spanner := c.box[hi] > E[*a1][1]+tol || c.box[lo] < E[*a0][0]-tol
			for _, d := range []int{1, -1} {
				for {
					j := *a0 - 1
					if d == 1 {
						j = *a1 + 1
					}
					if j < 0 || j >= n {
						break
					}
					st := strip(j)
					if axis == 1 && (c.r0 < hrows) != (j < hrows) {
						break
					}
					if !free(st, c) {
						break
					}
					l, hh := E[j][0], E[j][1]
					cover := math.Max(0, math.Min(hh, c.box[hi])-math.Max(l, c.box[lo])) / math.Max(1e-6, hh-l)
					cur := math.Abs(cc - (S[*a0][0]+S[*a1][1])/2)
					nw := math.Abs(cc - (S[j][0]+S[*a1][1])/2)
					if d == 1 {
						nw = math.Abs(cc - (S[*a0][0]+S[j][1])/2)
					}
					lcs := axis == 0 && learnedCS(c)
					if !(cover >= extCover || (spanner && nw < cur-1e-6) || (lcs && nw < cur-1e-6)) {
						break
					}
					if d == 1 {
						*a1 = j
					} else {
						*a0 = j
					}
					fill(st, c)
				}
			}
			for spanner { // the cell sticks out of its span on both sides
				jl, jr := *a0-1, *a1+1
				if jl < 0 || jr >= n || !(c.box[lo] < E[*a0][0]-tol && c.box[hi] > E[*a1][1]+tol) {
					break
				}
				if axis == 1 && ((c.r0 < hrows) != (jl < hrows) || (c.r0 < hrows) != (jr < hrows)) {
					break
				}
				st := append(strip(jl), strip(jr)...)
				if !free(st, c) {
					break
				}
				*a0, *a1 = jl, jr
				fill(st, c)
			}
		}
	}

	// multi-row header blocks: extend super-headers horizontally
	if hrows >= 2 {
		for r := 0; r < hrows-1; r++ {
			yLo, yHi := YE[r][1]-0.15*lh, YE[r+1][0]+0.15*lh
			var rowCells []*tcell
			for _, c := range cells {
				if c.r0 <= r && r <= c.r1 && c.r1 < hrows-1 {
					rowCells = append(rowCells, c)
				}
			}
			sort.SliceStable(rowCells, func(a, b int) bool { return rowCells[a].c0 < rowCells[b].c0 })
			haveRule := hr.m != nil && yHi > yLo
			fullR := haveRule && hr.isFullRule(XE, NC, yLo, yHi)
			flushLeft := func(c *tcell, f float64) bool { return math.Abs(c.box[0]-XE[c.c0][0]) <= f*lh }
			dirs := func(c *tcell) []int {
				if flushLeft(c, 0.6) {
					return []int{1}
				}
				return []int{1, -1}
			}
			below := func(j int) bool { return occ[[2]int{r + 1, j}] != nil }
			mid := func(e [2]float64) float64 { return (e[0] + e[1]) / 2 }
			// Pass A: cmidrule-guided extension (not under a full-width rule)
			if haveRule && !fullR {
				for _, c := range rowCells {
					for _, d := range dirs(c) {
						for {
							j := c.c0 - 1
							if d == 1 {
								j = c.c1 + 1
							}
							if j < 0 || j >= NC || (j == 0 && c.c0 > 0) {
								break
							}
							st := colStrip(c, j)
							if !free(st, c) {
								break
							}
							rx0, rx1 := mid(XE[j]), mid(XE[c.c0])
							if d == 1 {
								rx0, rx1 = mid(XE[c.c1]), mid(XE[j])
							}
							if !hr.hasCmidrule(rx0, rx1, yLo, yHi) {
								break
							}
							if d == 1 {
								c.c1 = j
							} else {
								c.c0 = j
							}
							fill(st, c)
						}
					}
				}
			}
			// Pass B1: flush-left super-headers
			var nonStub []*tcell
			for _, c := range rowCells {
				if c.c0 > 0 {
					nonStub = append(nonStub, c)
				}
			}
			allFL := len(nonStub) >= 2
			for _, c := range nonStub {
				allFL = allFL && flushLeft(c, 0.8)
			}
			if allFL {
				for _, c := range nonStub {
					for {
						j := c.c1 + 1
						if j >= NC {
							break
						}
						st := colStrip(c, j)
						if !free(st, c) || !below(j) {
							break
						}
						c.c1 = j
						fill(st, c)
					}
				}
			}
			// Pass B2: centred super-header extension
			for ci, c := range rowCells {
				cc := (c.box[0] + c.box[2]) / 2
				for _, d := range dirs(c) {
					for {
						j := c.c0 - 1
						if d == 1 {
							j = c.c1 + 1
						}
						if j < 0 || j >= NC || (j == 0 && c.c0 > 0) {
							break
						}
						st := colStrip(c, j)
						if !free(st, c) || !below(j) {
							break
						}
						if d == -1 && ci > 0 {
							prev := rowCells[ci-1]
							jm := mid(XS[j])
							pcc := (prev.box[0] + prev.box[2]) / 2
							if math.Abs(jm-pcc) < math.Abs(jm-cc) {
								break
							}
						}
						curErr := math.Abs(cc - (XS[c.c0][0]+XS[c.c1][1])/2)
						nm := (XS[j][0] + XS[c.c1][1]) / 2
						if d == 1 {
							nm = (XS[c.c0][0] + XS[j][1]) / 2
						}
						if math.Abs(cc-nm) < curErr-0.05*lh {
							if d == 1 {
								c.c1 = j
							} else {
								c.c0 = j
							}
							fill(st, c)
						} else {
							break
						}
					}
				}
				for { // symmetric +1 left and right under a cmidrule
					jl, jr := c.c0-1, c.c1+1
					if jl < 1 || jr >= NC {
						break
					}
					stl, str := colStrip(c, jl), colStrip(c, jr)
					if !(free(stl, c) && free(str, c) && below(jl) && below(jr)) {
						break
					}
					if haveRule && hr.hasCmidrule(XE[jl][0], XE[jr][1], yLo, yHi) {
						c.c0, c.c1 = jl, jr
						fill(append(stl, str...), c)
						continue
					}
					break
				}
			}
		}
	}
	// header block: a free slot under a header cell extends it down
	for r := 1; r < hrows; r++ {
		for k := 0; k < NC; k++ {
			if occ[[2]int{r, k}] == nil && occ[[2]int{r - 1, k}] != nil {
				c := occ[[2]int{r - 1, k}]
				st := rowStrip(c, r)
				if c.r1 == r-1 && allFree(st) {
					c.r1 = r
					fill(st, c)
				}
			}
		}
	}
	// a header cell positioned above its row's midline moves up a row
	for r := hrows - 2; r >= 0; r-- {
		yMid := (YE[r][1] + YE[r+1][0]) / 2
		for k := 0; k < NC; k++ {
			c := occ[[2]int{r + 1, k}]
			if occ[[2]int{r, k}] != nil || c == nil || c.r0 != r+1 {
				continue
			}
			if c.box[1] >= yMid-0.15*lh {
				continue
			}
			st := rowStrip(c, r)
			if allFree(st) {
				c.r0 = r
				fill(st, c)
			}
		}
	}
	// learned multi-row spans (rspan == 1)
	byR0 := append([]*tcell(nil), cells...)
	sort.SliceStable(byR0, func(a, b int) bool { return byR0[a].r0 < byR0[b].r0 })
	for _, c := range byR0 {
		rs := false
		for _, i := range c.mem {
			rs = rs || t.RSpan[i] == 1
		}
		if !rs {
			continue
		}
		for c.r1+1 < NR {
			r := c.r1 + 1
			if (c.r0 < hrows) != (r < hrows) {
				break
			}
			st := rowStrip(c, r)
			other := false
			for k := 0; k < NC; k++ {
				if !(c.c0 <= k && k <= c.c1) && occ[[2]int{r, k}] != nil {
					other = true
				}
			}
			if !allFree(st) || !other {
				break
			}
			c.r1 = r
			fill(st, c)
		}
	}

	// collapse rows / columns where no cell is anchored
	var keepR, keepC []int
	for r := 0; r < NR; r++ {
		anch := false
		for _, c := range cells {
			anch = anch || c.r0 == r
		}
		if anch || !anyOcc(rect(r, r, 0, NC-1)) {
			keepR = append(keepR, r)
		}
	}
	for k := 0; k < NC; k++ {
		anch := false
		for _, c := range cells {
			anch = anch || c.c0 == k
		}
		if anch || !anyOcc(rect(0, NR-1, k, k)) {
			keepC = append(keepC, k)
		}
	}
	rmap, kmap := map[int]int{}, map[int]int{}
	for i, r := range keepR {
		rmap[r] = i
	}
	for i, k := range keepC {
		kmap[k] = i
	}
	h2 := 0
	for _, r := range keepR {
		if r < hrows {
			h2++
		}
	}
	g := &grid{NRows: len(keepR), NCols: len(keepC), HeaderRows: h2}
	cover := map[[2]int]int{}
	for _, c := range cells {
		r0, c0 := rmap[c.r0], kmap[c.c0]
		r1, c1 := r0, c0
		for _, r := range keepR {
			if c.r0 <= r && r <= c.r1 {
				r1 = max(r1, rmap[r])
			}
		}
		for _, k := range keepC {
			if c.c0 <= k && k <= c.c1 {
				c1 = max(c1, kmap[k])
			}
		}
		lines := append([]int(nil), c.mem...)
		sort.Ints(lines)
		bb := orig[c.mem[0]]
		for _, i := range c.mem {
			o := orig[i]
			bb = box{math.Min(bb[0], o[0]), math.Min(bb[1], o[1]), math.Max(bb[2], o[2]), math.Max(bb[3], o[3])}
		}
		g.Cells = append(g.Cells, gridCell{
			Row: r0, Col: c0, RowSpan: r1 - r0 + 1, ColSpan: c1 - c0 + 1,
			Text: cellText(ls, B, c.mem), Lines: lines,
			BBox:   ocr.Rect{X0: bb[0], Y0: bb[1], X1: bb[2], Y1: bb[3]},
			Header: r0 < h2 || hd(c),
		})
		for r := r0; r <= r1; r++ {
			for k := c0; k <= c1; k++ {
				cover[[2]int{r, k}]++
			}
		}
	}
	for r := 0; r < g.NRows; r++ {
		for k := 0; k < g.NCols; k++ {
			if cover[[2]int{r, k}] == 0 {
				g.Cells = append(g.Cells, gridCell{Row: r, Col: k, RowSpan: 1, ColSpan: 1, Header: r < h2, Empty: true})
				cover[[2]int{r, k}] = 1
			}
		}
	}
	sort.SliceStable(g.Cells, func(a, b int) bool {
		if g.Cells[a].Row != g.Cells[b].Row {
			return g.Cells[a].Row < g.Cells[b].Row
		}
		return g.Cells[a].Col < g.Cells[b].Col
	})
	g.OK = len(cover) == g.NRows*g.NCols
	for _, v := range cover {
		g.OK = g.OK && v == 1
	}
	return g
}
