package myna

import (
	"math"
	"slices"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

// A table block's words are read twice: WordGraph's table model and TabNet
// each say which words share a cell, a row and a column.
const (
	tableBand  = 384 // words the table model reads at once
	tabNetBand = 300
	tabWeight  = 0.4 // TabNet's share of the blend
	keepGap    = 0.7 // a gap this many text heights wide cuts a segment
	spanRow    = 0.6
	spanCol    = 0.5
	tabFeat    = 18
	tabPair    = 10
)

type cell struct {
	r0, r1, c0, c1 int
	words          []int
	head           bool
}

type grid struct {
	cells      []cell
	nrow, ncol int
}

// tabWord is a word of a table, relative to the table's corner.
type tabWord struct {
	box  [4]float64
	text string
}

func (w tabWord) box32() [4]float32 {
	return [4]float32{float32(w.box[0]), float32(w.box[1]), float32(w.box[2]), float32(w.box[3])}
}

// tabText are the cues TabNet gets of a word's text.
func tabText(t string) [10]float64 {
	rs := []rune(t)
	n := float64(max(len(rs), 1))
	var digits, letters, upper, other int
	for _, r := range rs {
		if isDigitRune(r) {
			digits++
		}
		if unicode.IsLetter(r) {
			letters++
		}
		if unicode.IsUpper(r) {
			upper++
		}
		if !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			other++
		}
	}
	dash := false
	switch t {
	case "–", "-", "—", "−", "NA", "n/a", "N/A", "ND", "nd", "…", "...":
		dash = true
	}
	return [10]float64{float64(min(len(rs), 30)) / 10, float64(digits) / n, float64(letters) / n, float64(upper) / n,
		float64(other) / n, flag(amount.MatchString(t)), flag(len(rs) > 0 && unicode.IsUpper(rs[0])),
		flag(strings.HasSuffix(t, ":")), flag(strings.ContainsAny(t, "%(")), flag(dash)}
}

// tabInputs are TabNet's features of each word and of each pair.
func tabInputs(words []tabWord) (feats []float32, ids []int64, pairsF []float32) {
	n := len(words)
	b := make([][4]float32, n)
	hs := make([]float32, n)
	for i, w := range words {
		b[i] = w.box32()
		hs[i] = b[i][3] - b[i][1]
	}
	u0 := unionOf(b)
	x0, y0 := u0[0], u0[1]
	W := float32(max(float64(u0[2]-x0), 1))
	H := float32(max(float64(u0[3]-y0), 1))
	h := float32(max(float64(median32(hs)), 1))
	u := make([][4]float32, n)
	feats = make([]float32, n*tabFeat)
	ids = make([]int64, n)
	for i, q := range b {
		u[i] = [4]float32{(q[0] - x0) / h, (q[1] - y0) / h, (q[2] - x0) / h, (q[3] - y0) / h}
		f := feats[i*tabFeat : (i+1)*tabFeat]
		f[0], f[1], f[2], f[3] = (q[0]-x0)/W, (q[1]-y0)/H, (q[2]-x0)/W, (q[3]-y0)/H
		f[4], f[5] = (q[2]-q[0])/h/10, (q[3]-q[1])/h
		f[6], f[7] = float32(float64(W)/float64(h)/100), float32(float64(H)/float64(h)/100)
		for k, v := range tabText(words[i].text) {
			f[8+k] = float32(v)
		}
		ids[i] = shapeID(words[i].text, 10)
	}

	// printed lines, by vertical overlap
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(i, j int) int { return cmpFloat((u[i][1]+u[i][3])/2, (u[j][1]+u[j][3])/2) })
	line := make([]int, n)
	var members [][]int
	lo, hi := u[order[0]][1], u[order[0]][3]
	members = [][]int{{order[0]}}
	for _, i := range order[1:] {
		over := min(hi, u[i][3]) - max(lo, u[i][1])
		if over > 0.5*min(hi-lo, u[i][3]-u[i][1]) {
			lo, hi = min(lo, u[i][1]), max(hi, u[i][3])
		} else {
			members = append(members, nil)
			lo, hi = u[i][1], u[i][3]
		}
		k := len(members) - 1
		members[k] = append(members[k], i)
		line[i] = k
	}
	// the widest space on the way between two words of a line
	widest := make([]float32, n*n)
	for i := range widest {
		widest[i] = -1
	}
	for _, m := range members {
		slices.Sort(m)
		slices.SortStableFunc(m, func(a, b int) int { return cmpFloat(u[a][0], u[b][0]) })
		if len(m) < 2 {
			continue
		}
		gaps := make([]float32, len(m)-1)
		right := u[m[0]][2]
		for k := 1; k < len(m); k++ {
			gaps[k-1] = max(u[m[k]][0]-right, 0)
			right = max(right, u[m[k]][2])
		}
		for a := range m {
			widest[m[a]*n+m[a]] = 0
			w := float32(0)
			for b := a + 1; b < len(m); b++ {
				w = max(w, gaps[b-1])
				widest[m[a]*n+m[b]], widest[m[b]*n+m[a]] = w, w
			}
		}
	}

	pairsF = make([]float32, n*n*tabPair)
	for i, a := range u {
		for j, c := range u {
			p := pairsF[(i*n+j)*tabPair : (i*n+j+1)*tabPair]
			ox := min(a[2], c[2]) - max(a[0], c[0])
			oy := min(a[3], c[3]) - max(a[1], c[1])
			wmin := max(min(a[2]-a[0], c[2]-c[0]), 0.3)
			hmin := max(min(a[3]-a[1], c[3]-c[1]), 0.3)
			p[0] = signedLog((c[0]+c[2])/2 - (a[0]+a[2])/2)
			p[1] = signedLog((c[1]+c[3])/2 - (a[1]+a[3])/2)
			p[2], p[3] = min(max(ox/wmin, -3), 1), min(max(oy/hmin, -3), 1)
			p[4], p[5] = signedLog(c[0]-a[0]), signedLog(c[2]-a[2])
			p[6], p[7] = signedLog(-ox), signedLog(-oy)
			p[8] = float32(flag(line[i] == line[j]))
			p[9] = -1
			if g := widest[i*n+j]; g >= 0 {
				p[9] = log1p32(g)
			}
		}
	}
	return feats, ids, pairsF
}

// cellBands cuts a long table into groups of about size words, between lines.
func cellBands(words []tabWord) [][]int {
	n := len(words)
	all := make([]int, n)
	for i := range all {
		all[i] = i
	}
	if n <= tabNetBand {
		return [][]int{all}
	}
	yc, hs := make([]float64, n), make([]float32, n)
	for i, w := range words {
		yc[i], hs[i] = (w.box[1]+w.box[3])/2, float32(w.box[3]-w.box[1])
	}
	hh := max(float64(median32(hs)), 1)
	slices.SortStableFunc(all, func(i, j int) int { return cmpFloat(float32(yc[i]), float32(yc[j])) })
	var out [][]int
	from := 0
	for k := 1; k < n; k++ {
		if yc[all[k]]-yc[all[k-1]] > 0.5*hh && k-from >= tabNetBand {
			out = append(out, all[from:k])
			from = k
		}
	}
	return append(out, all[from:])
}

func sigmoid(v float32) float32 { return 1 / (1 + exp32(-v)) }

// tabNet returns, for each head, the probability of every ordered word pair,
// and four flags per word.
func (l *layoutModel) tabNet(words []tabWord) (pair [3][]float32, node []float32, err error) {
	n := len(words)
	low := sigmoid(-30)
	for k := range pair {
		pair[k] = make([]float32, n*n)
		for i := range pair[k] {
			pair[k][i] = low
		}
	}
	node = make([]float32, n*4)
	for _, g := range cellBands(words) {
		sub := make([]tabWord, len(g))
		for i, k := range g {
			sub[i] = words[k]
		}
		m := len(g)
		f, ids, pf := tabInputs(sub)
		mask := make([]int64, m)
		for i := range mask {
			mask[i] = 1
		}
		res, err := l.tab.Run(map[string]*onnx.Tensor{
			"feats": onnx.FromFloats(f, 1, m, tabFeat),
			"ids":   onnx.FromInts(ids, 1, m),
			"pairf": onnx.FromFloats(pf, 1, m, m, tabPair),
			"mask":  {DType: onnx.Bool, Shape: []int{1, m}, I: mask},
		})
		if err != nil {
			return pair, node, err
		}
		p := res[l.tab.Outputs[0].Name].AsFloat()
		nd := res[l.tab.Outputs[1].Name].AsFloat()
		for i, a := range g {
			for k := range 3 {
				for j, b := range g {
					pair[k][a*n+b] = sigmoid(p[(k*m+i)*m+j])
				}
			}
			for k := range 4 {
				node[a*4+k] = sigmoid(nd[i*4+k])
			}
		}
	}
	return pair, node, nil
}

// cellPieces numbers each word's piece: a segment's words, cut at wide gaps.
func cellPieces(words []tabWord, seg []int) []int {
	by := map[int][]int{}
	var order []int
	for i, s := range seg {
		if by[s] == nil {
			order = append(order, s)
		}
		by[s] = append(by[s], i)
	}
	slices.Sort(order)
	out := make([]int, len(words))
	k := 0
	for _, s := range order {
		ids := by[s]
		slices.SortStableFunc(ids, func(a, b int) int { return cmpFloat(float32(words[a].box[0]), float32(words[b].box[0])) })
		h := max(words[ids[0]].box[3]-words[ids[0]].box[1], 1)
		out[ids[0]] = k
		for i := 1; i < len(ids); i++ {
			if words[ids[i]].box[0]-words[ids[i-1]].box[2] >= keepGap*h {
				k++
			}
			out[ids[i]] = k
		}
		k++
	}
	return out
}

// lanes puts m cells into rows or columns: the cells that do not span are
// clustered and ordered by position; a spanning cell covers the ones it links
// to.
func lanes(m int, links []link, span []bool, centre []float32) (pos [][2]int, count int) {
	var base []int
	for k := range m {
		if !span[k] {
			base = append(base, k)
		}
	}
	if len(base) == 0 {
		for k := range m {
			base = append(base, k)
		}
	}
	at := make([]int, m)
	for i := range at {
		at[i] = -1
	}
	for i, k := range base {
		at[k] = i
	}
	var sub []link
	for _, l := range links {
		if at[l.a] >= 0 && at[l.b] >= 0 {
			sub = append(sub, link{at[l.a], at[l.b], l.sum, l.n})
		}
	}
	groups := clusters(len(base), sub, 0.5)
	for _, g := range groups {
		for i, k := range g {
			g[i] = base[k]
		}
	}
	mid := func(g []int) float32 {
		v := make([]float32, len(g))
		for i, k := range g {
			v[i] = centre[k]
		}
		return median32(v)
	}
	slices.SortStableFunc(groups, func(a, b []int) int { return cmpFloat(mid(a), mid(b)) })
	pos = make([][2]int, m)
	group := make([]int, m)
	for i := range group {
		group[i] = -1
	}
	gc := make([]float32, len(groups))
	for i, g := range groups {
		gc[i] = mid(g)
		for _, k := range g {
			group[k], pos[k] = i, [2]int{i, i}
		}
	}
	for k := range m {
		if group[k] >= 0 {
			continue
		}
		sum := make([]float64, len(groups))
		n := make([]int, len(groups))
		for _, l := range links {
			if l.a != k && l.b != k {
				continue
			}
			o := l.a
			if o == k {
				o = l.b
			}
			if g := group[o]; g >= 0 {
				sum[g] += l.sum
				n[g] += l.n
			}
		}
		first, last := -1, -1
		for g := range groups {
			if n[g] > 0 && sum[g]/float64(n[g]) > 0.5 {
				if first < 0 {
					first = g
				}
				last = g
			}
		}
		if first < 0 {
			first = 0
			for g := range gc {
				if abs32(centre[k]-gc[g]) < abs32(centre[k]-gc[first]) {
					first = g
				}
			}
			last = first
		}
		pos[k] = [2]int{first, last}
	}
	return pos, max(len(groups), 1)
}

// resolveOverlaps gives a column (or row) claimed by two cells of one row (or
// column) to the one whose centre is nearer.
func resolveOverlaps(rows, cols [][2]int, box [][4]float32, axis int) [][2]int {
	m := len(cols)
	ctr := make([]float32, m)
	for k, b := range box {
		ctr[k] = (b[axis] + b[axis+2]) / 2
	}
	single := map[int][]float32{}
	for k := range m {
		if cols[k][0] == cols[k][1] {
			single[cols[k][0]] = append(single[cols[k][0]], ctr[k])
		}
	}
	out := slices.Clone(cols)
	for k := range m {
		for j := k + 1; j < m; j++ {
			if rows[k][1] < rows[j][0] || rows[j][1] < rows[k][0] {
				continue
			}
			a, b := out[k], out[j]
			if a[1] < b[0] || b[1] < a[0] || a[0] == a[1] && b[0] == b[1] {
				continue
			}
			for c := max(a[0], b[0]); c <= min(a[1], b[1]); c++ {
				v, ok := single[c]
				if !ok {
					continue
				}
				x := median32(v)
				other := k
				if abs32(ctr[k]-x) <= abs32(ctr[j]-x) {
					other = j
				}
				o := out[other]
				switch {
				case o[0] == o[1]:
				case c == o[0]:
					out[other] = [2]int{o[0] + 1, o[1]}
				case c == o[1]:
					out[other] = [2]int{o[0], o[1] - 1}
				}
			}
		}
	}
	return out
}

// mergeColumns joins adjacent columns that never show two different cells in
// one row, and whose cells overlap or one of which is empty.
func mergeColumns(st grid, box [][4]float32, hasText []bool) grid {
	shows := func(c int) map[int]int {
		out := map[int]int{}
		for k, x := range st.cells {
			if hasText[k] && x.c0 <= c && c <= x.c1 {
				for r := x.r0; r <= x.r1; r++ {
					out[r] = k
				}
			}
		}
		return out
	}
	extent := func(c int) (lo, hi float32, ok bool) {
		for k, x := range st.cells {
			if x.c0 != c || x.c1 != c || !hasText[k] {
				continue
			}
			if !ok {
				lo, hi, ok = box[k][0], box[k][2], true
			}
			lo, hi = min(lo, box[k][0]), max(hi, box[k][2])
		}
		return
	}
	// own counts the rows whose cell the other column does not show at all
	own := func(a, b map[int]int) (n int) {
		there := map[int]bool{}
		for _, k := range b {
			there[k] = true
		}
		for _, k := range a {
			if !there[k] {
				n++
			}
		}
		return n
	}
	for c := 0; c < st.ncol-1; {
		a, b := shows(c), shows(c+1)
		clash := false
		for r, k := range a {
			if other, ok := b[r]; ok && other != k {
				clash = true
			}
		}
		ok := !clash && (min(own(a, b), own(b, a)) >= 1 || len(a) == 0 || len(b) == 0)
		if ok && len(a) > 0 && len(b) > 0 {
			al, ah, aok := extent(c)
			bl, bh, bok := extent(c + 1)
			ok = !aok || !bok || min(ah, bh) > max(al, bl)
		}
		if !ok {
			c++
			continue
		}
		for i := range st.cells {
			x := &st.cells[i]
			if x.c0 > c {
				x.c0--
			}
			if x.c1 > c {
				x.c1--
			}
		}
		st.ncol--
	}
	return st
}

// cellLines rejoins a cell's words hyphenated at a line break.
func cellLines(lines []string) []string {
	var out []string
	for _, t := range lines {
		if len(out) > 0 {
			prev := []rune(out[len(out)-1])
			first := []rune(t)
			if len(prev) > 1 && prev[len(prev)-1] == '-' && unicode.IsLetter(prev[len(prev)-2]) &&
				len(first) > 0 && unicode.IsLower(first[0]) {
				n := len(prev) - 1
				from := n
				for from > 0 && unicode.IsLetter(prev[from-1]) {
					from--
				}
				x := prev[from:n]
				// a single letter or an acronym before the hyphen is a compound
				if len(x) == 1 || !slices.ContainsFunc(x, func(r rune) bool { return !unicode.IsUpper(r) }) {
					out[len(out)-1] += t
				} else {
					out[len(out)-1] = string(prev[:n]) + t
				}
				continue
			}
		}
		out = append(out, t)
	}
	return out
}

// cellText is a cell's words in reading order, one string per printed line.
func cellText(words []tabWord, ids []int) []string {
	mid := func(i int) float64 { return (words[i].box[1] + words[i].box[3]) / 2 }
	ws := slices.Clone(ids)
	slices.SortStableFunc(ws, func(i, j int) int {
		switch a, b := mid(i), mid(j); {
		case a < b:
			return -1
		case a > b:
			return 1
		}
		return cmpFloat(float32(words[i].box[0]), float32(words[j].box[0]))
	})
	var tall []float64
	for _, i := range ws {
		if strings.ContainsFunc(words[i].text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) {
			tall = append(tall, words[i].box[3]-words[i].box[1])
		}
	}
	common := 0.0
	if len(tall) > 0 {
		common = median(tall)
	}
	var lines [][]int
	for _, i := range ws {
		h := max(words[i].box[3]-words[i].box[1], common)
		if n := len(lines); n > 0 {
			sum := 0.0
			for _, j := range lines[n-1] {
				sum += mid(j)
			}
			if math.Abs(mid(i)-sum/float64(len(lines[n-1]))) < 0.5*h {
				lines[n-1] = append(lines[n-1], i)
				continue
			}
		}
		lines = append(lines, []int{i})
	}
	join := func(l []int) string {
		s := make([]string, len(l))
		for k, i := range l {
			s[k] = words[i].text
		}
		return strings.Join(s, " ")
	}
	var out []string
	for _, l := range lines {
		rtl := mostlyRTL([]string{join(l)})
		slices.SortStableFunc(l, func(i, j int) int {
			if rtl {
				return cmpFloat(float32(-words[i].box[2]), float32(-words[j].box[2]))
			}
			return cmpFloat(float32(words[i].box[0]), float32(words[j].box[0]))
		})
		out = append(out, join(l))
	}
	return out
}

var htmlText = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;")

// tableHTML writes a grid: each cell at its top left slot with its spans,
// header rows from the top as <th>.
func tableHTML(words []tabWord, st grid) string {
	cells := slices.Clone(st.cells)
	at := make([]int, st.nrow*st.ncol) // cell number, -1 empty, -2 covered
	cover := map[int]int{}
	for i := range at {
		at[i] = -1
	}
	for k, x := range cells {
		slot := x.r0*st.ncol + x.c0
		if at[slot] == -1 {
			at[slot] = k
			for r := x.r0; r <= x.r1; r++ {
				for c := x.c0; c <= x.c1; c++ {
					if s := r*st.ncol + c; s != slot && at[s] == -1 {
						at[s], cover[s] = -2, k
					}
				}
			}
			continue
		}
		j := at[slot]
		if j < 0 {
			j = cover[slot]
		}
		cells[j].words = append(slices.Clone(cells[j].words), x.words...)
	}
	heads := 0
	for r := range st.nrow {
		n, h := 0, 0
		for _, k := range at[r*st.ncol : (r+1)*st.ncol] {
			if k >= 0 {
				n++
				if cells[k].head {
					h++
				}
			}
		}
		if n > 0 && float64(h)/float64(n) > 0.5 && heads == r {
			heads++
		}
	}
	out := []string{"<table>"}
	for r := range st.nrow {
		tag := "td"
		if r < heads {
			tag = "th"
		}
		row := "<tr>"
		for _, k := range at[r*st.ncol : (r+1)*st.ncol] {
			switch {
			case k == -1:
				row += "<" + tag + "></" + tag + ">"
			case k >= 0:
				x := cells[k]
				row += "<" + tag
				if x.r1 > x.r0 {
					row += ` rowspan="` + itoa(x.r1-x.r0+1) + `"`
				}
				if x.c1 > x.c0 {
					row += ` colspan="` + itoa(x.c1-x.c0+1) + `"`
				}
				lines := cellLines(cellText(words, x.words))
				for i, t := range lines {
					lines[i] = htmlText.Replace(t)
				}
				row += ">" + strings.Join(lines, "<br>") + "</" + tag + ">"
			}
		}
		out = append(out, row+"</tr>")
	}
	out = append(out, "</table>")
	return strings.Join(out, "\n")
}

// table returns the HTML of a table block's segments, or "" when they have
// fewer than two words.
func (l *layoutModel) table(segs []segment) (string, error) {
	gw := modelWords(segs)
	n := len(gw)
	if n < 2 {
		return "", nil
	}
	boxes := make([][4]float32, n)
	for i, w := range gw {
		boxes[i] = w.box
	}
	u := unionOf(boxes)
	x0, y0 := float64(u[0]), float64(u[1])
	words := make([]tabWord, n)
	seg := make([]int, n)
	for i := range gw {
		b := boxes[i]
		words[i] = tabWord{[4]float64{float64(b[0]) - x0, float64(b[1]) - y0, float64(b[2]) - x0, float64(b[3]) - y0}, gw[i].text}
		gw[i].box = words[i].box32()
		seg[i] = gw[i].seg
	}
	W := float32(max(float64(u[2])-x0, 1))
	H := float32(max(float64(u[3])-y0, 1))

	flags := make([]float32, n*4)
	var links [3][]link // heads: cell, row, column
	for _, ids := range bands(gw, tableBand) {
		g := prepare(subset(gw, ids), W, H, nil)
		_, tab, el, err := network(l.tabGraph, g, taskTable)
		if err != nil {
			return "", err
		}
		for i, k := range ids {
			for c := range 4 {
				flags[k*4+c] = sigmoid(tab[i*4+c])
			}
		}
		heads := len(el) / (g.n * kAll)
		for h := range links {
			for _, p := range pairs(g, el, heads, h+1) {
				p.a, p.b = ids[p.a], ids[p.b]
				links[h] = append(links[h], p)
			}
		}
	}
	pt, node, err := l.tabNet(words)
	if err != nil {
		return "", err
	}
	for h := range links {
		for i := range links[h] {
			p := &links[h][i]
			p.sum = (1-tabWeight)*p.sum + tabWeight*float64(pt[h][p.a*n+p.b])
		}
	}
	for i := range flags {
		flags[i] = float32(1-tabWeight)*flags[i] + float32(tabWeight)*node[i]
	}

	// cells: clusters of a segment's pieces
	piece := cellPieces(words, seg)
	npc := slices.Max(piece) + 1
	members := make([][]int, npc)
	for i, k := range piece {
		members[k] = append(members[k], i)
	}
	var cells [][]int
	for _, g := range clusters(npc, between(links[0], piece), 0.5) {
		var c []int
		for _, k := range g {
			c = append(c, members[k]...)
		}
		slices.Sort(c)
		cells = append(cells, c)
	}
	m := len(cells)
	cid := make([]int, n)
	box := make([][4]float32, m)
	text := make([]bool, m)
	var rspan, cspan []bool
	var head []bool
	cy, cx := make([]float32, m), make([]float32, m)
	for k, c := range cells {
		var f [4]float32
		var bs [][4]float32
		for _, i := range c {
			cid[i] = k
			bs = append(bs, boxes[i])
			for j := range 4 {
				f[j] += flags[i*4+j]
			}
		}
		for j := range f {
			f[j] /= float32(len(c))
		}
		box[k] = unionOf(bs)
		cx[k], cy[k] = (box[k][0]+box[k][2])/2, (box[k][1]+box[k][3])/2
		head = append(head, f[0] > 0.5)
		rspan = append(rspan, f[2] > spanRow)
		cspan = append(cspan, f[3] > spanCol)
		text[k] = slices.ContainsFunc(cellText(words, c), func(s string) bool { return strings.TrimSpace(s) != "" })
	}
	rows, nrow := lanes(m, between(links[1], cid), rspan, cy)
	cols, ncol := lanes(m, between(links[2], cid), cspan, cx)
	cols = resolveOverlaps(rows, cols, box, 0)
	rows = resolveOverlaps(cols, rows, box, 1)
	st := grid{nrow: nrow, ncol: ncol}
	for k := range cells {
		st.cells = append(st.cells, cell{rows[k][0], rows[k][1], cols[k][0], cols[k][1], cells[k], head[k]})
	}
	return tableHTML(words, mergeColumns(st, box, text)), nil
}
