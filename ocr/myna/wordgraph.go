package myna

import (
	"container/heap"
	"hash/crc32"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

// WordGraph reads a page's words as a graph: each attends to its neighbours,
// and the network says which words share a block and what each block is.
const (
	kNear, kRow, kCol = 16, 12, 12
	kAll              = kNear + kRow + kCol
	nFeat             = 51
	nEdge             = 18
	shapeBuckets      = 512
	maxWords          = 2048

	taskPage, taskTable, taskCJK = 0, 1, 2 // the multi-task model's task input
)

var classes = []string{"none", "Caption", "Footnote", "Formula", "List-item", "Page-footer", "Page-header", "Picture",
	"Section-header", "Table", "Text", "Title"}

var classLabel = []string{"text", "caption", "footnote", "equation", "list", "page_furniture", "page_furniture", "figure",
	"heading", "table", "text", "heading"}

const picture = 7

// gword is a word as the network sees it.
type gword struct {
	box       [4]float32
	text      string
	size      float64
	line      int
	seg       int
	pos, nseg int
}

// modelWords are the segments' words that are not blank.
func modelWords(segs []segment) []gword {
	var out []gword
	for si, s := range segs {
		var keep []word
		for _, w := range s.words {
			if strings.TrimFunc(w.text, unicode.IsSpace) != "" {
				keep = append(keep, w)
			}
		}
		for k, w := range keep {
			out = append(out, gword{w.box, w.text, s.size, s.line, si, k, len(keep)})
		}
	}
	return out
}

var (
	enumCue    = regexp.MustCompile(`^(\(?\p{Nd}{1,3}[.)]|\(?[a-zA-Z][.)]|\(?[ivxIVX]{1,5}[.)])$`)
	captionCue = regexp.MustCompile(`(?i)^(fig(ure)?|tab(le)?|chart|exhibit|graph|plate|scheme|source|note|notes)s?\.?$`)
	numberCue  = regexp.MustCompile(`^[\p{Nd}.,%()$€£+\-−]+$`)
)

const (
	bulletMarks = "•◦▪▫■□●○◆◇►▸‣⁃–—-*·∙➢➤✓✔"
	mathMarks   = "=+−∑∫√≤≥≈±×÷∂∞∈∉⊂⊆∪∩∀∃∇αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ^_{}\\|<>"
)

func isLetterRune(r rune) bool { return unicode.IsLetter(r) }

// isDigitRune is Python's str.isdigit: decimals, superscripts and circled
// digits.
func isDigitRune(r rune) bool {
	return unicode.IsDigit(r) || r == '²' || r == '³' || r == '¹' || r >= 0x2070 && r <= 0x2089 && unicode.Is(unicode.No, r) ||
		r >= 0x2460 && r <= 0x249b || r >= 0x2776 && r <= 0x2793
}

// shapeID numbers a word's outline, as "Xxxx" or "d.d", cut to n letters.
func shapeID(t string, n int) int64 {
	var out []rune
	for _, r := range t {
		switch {
		case r >= 'A' && r <= 'Z':
			r = 'X'
		case r >= 'a' && r <= 'z':
			r = 'x'
		case r >= '0' && r <= '9':
			r = 'd'
		case r > 127:
			r = 'u'
		}
		if n := len(out); n >= 2 && r != '\n' && out[n-1] == r && out[n-2] == r {
			continue
		}
		out = append(out, r)
	}
	return int64(crc32.ChecksumIEEE([]byte(string(out[:min(len(out), n)]))) % shapeBuckets)
}

func isBullet(t string) bool { return len([]rune(t)) == 1 && strings.Contains(bulletMarks, t) }

func flag(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// textFeatures are the cues of a word's own text.
func textFeatures(t string) [14]float64 {
	rs := []rune(t)
	n := float64(max(len(rs), 1))
	var digits, letters, upper, other, maths int
	allUpper := true
	for _, r := range rs {
		if isDigitRune(r) {
			digits++
		}
		if unicode.IsLetter(r) {
			letters++
			if unicode.IsUpper(r) {
				upper++
			} else {
				allUpper = false
			}
		}
		if !unicode.IsLetter(r) && !unicode.IsNumber(r) {
			other++
		}
		if strings.ContainsRune(mathMarks, r) {
			maths++
		}
	}
	return [14]float64{
		math.Log1p(float64(len(rs))) / 3,
		float64(digits) / n,
		float64(letters) / n,
		float64(upper) / float64(max(letters, 1)),
		float64(other) / n,
		flag(isBullet(t)),
		flag(enumCue.MatchString(t)),
		flag(strings.HasSuffix(t, ".")),
		flag(strings.HasSuffix(t, ":")),
		flag(len(rs) > 0 && unicode.IsUpper(rs[0])),
		flag(letters >= 2 && allUpper),
		flag(numberCue.MatchString(t)),
		flag(strings.Contains(t, "@") || strings.Contains(t, "http") || strings.Contains(t, "www.")),
		float64(maths) / n,
	}
}

// graph is the network's input.
type graph struct {
	n     int
	feats []float32
	ids   []int64
	nb    []int64
	nbm   []int64
	edges []float32
}

func abs32(v float32) float32   { return float32(math.Abs(float64(v))) }
func log32(v float32) float32   { return float32(math.Log(float64(v))) }
func log1p32(v float32) float32 { return float32(math.Log1p(float64(v))) }
func exp32(v float32) float32   { return float32(math.Exp(float64(v))) }
func hypot32(a, b float32) float32 {
	return float32(math.Sqrt(float64(a)*float64(a) + float64(b)*float64(b)))
}

// signedLog compresses a signed distance.
func signedLog(v float32) float32 {
	switch {
	case v > 0:
		return log1p32(v)
	case v < 0:
		return -log1p32(-v)
	}
	return 0
}

// neighbours picks each word's nearest words by gap, along its row and along
// its column; ties go to the lower index. kind records which found each.
func neighbours(u [][4]float32) (nb, nbm []int64, kind []float32) {
	n := len(u)
	nb, nbm, kind = make([]int64, n*kAll), make([]int64, n*kAll), make([]float32, n*kAll*3)
	for i := range n {
		for k := range kAll {
			nb[i*kAll+k] = int64(i)
		}
	}
	if n <= 1 {
		return nb, nbm, kind
	}
	cx, cy, h := make([]float32, n), make([]float32, n), make([]float32, n)
	for i, b := range u {
		cx[i], cy[i], h[i] = (b[0]+b[2])/2, (b[1]+b[3])/2, max(b[3]-b[1], 0.3)
	}
	type near struct {
		d float32
		j int
	}
	var lists [3][]near
	sel := make([]uint8, n)
	for i, a := range u {
		for k := range lists {
			lists[k] = lists[k][:0]
		}
		for j, b := range u {
			if j == i {
				continue
			}
			gx := max(0, b[0]-a[2], a[0]-b[2])
			gy := max(0, b[1]-a[3], a[1]-b[3])
			dc := float32(0.01) * hypot32(cx[j]-cx[i], cy[j]-cy[i])
			lists[0] = append(lists[0], near{hypot32(gx, gy) + dc, j})
			if abs32(cy[j]-cy[i]) < 0.6*min(h[j], h[i]) {
				lists[1] = append(lists[1], near{gx + dc, j})
			}
			if min(a[2], b[2])-max(a[0], b[0]) > 0 || abs32(cx[j]-cx[i]) < 1 {
				lists[2] = append(lists[2], near{gy + dc, j})
			}
		}
		clear(sel)
		for k, take := range [3]int{kNear, kRow, kCol} {
			slices.SortFunc(lists[k], func(x, y near) int {
				if c := cmpFloat(x.d, y.d); c != 0 {
					return c
				}
				return x.j - y.j
			})
			for _, v := range lists[k][:min(take, len(lists[k]))] {
				sel[v.j] |= 1 << k
			}
		}
		slot := 0
		for j, s := range sel {
			if s == 0 || slot >= kAll {
				continue
			}
			at := i*kAll + slot
			nb[at], nbm[at] = int64(j), 1
			for k := range 3 {
				kind[at*3+k] = float32(s >> k & 1)
			}
			slot++
		}
	}
	return nb, nbm, kind
}

// widestGaps gives, for two words of one line, the widest space on the way
// from one to the other.
func widestGaps(u [][4]float32, words []gword) func(i, j int) float32 {
	lines := map[int][]int{}
	for i, w := range words {
		lines[w.line] = append(lines[w.line], i)
	}
	pos := make([]int, len(words))
	gaps := map[int][]float32{}
	for li, ids := range lines {
		slices.SortStableFunc(ids, func(a, b int) int { return cmpFloat(u[a][0], u[b][0]) })
		var g []float32
		right := float32(math.Inf(-1))
		for k, i := range ids {
			pos[i] = k
			if k > 0 {
				g = append(g, max(u[i][0]-right, 0))
			}
			right = max(right, u[i][2])
		}
		gaps[li] = g
	}
	return func(i, j int) float32 {
		a, b := pos[i], pos[j]
		if a > b {
			a, b = b, a
		}
		if a == b {
			return 0
		}
		return slices.Max(gaps[words[i].line][a:b])
	}
}

// prepare turns a page's words into the network's inputs; geometry is in units
// of the median word height.
func prepare(words []gword, width, height float32, rules *ruling) graph {
	n := len(words)
	g := graph{n: n, feats: make([]float32, n*nFeat), ids: make([]int64, n)}
	if n == 0 {
		return g
	}
	W, H := width, height
	hs, sizes := make([]float32, n), make([]float32, n)
	for i, w := range words {
		hs[i], sizes[i] = max(w.box[3]-w.box[1], 1), float32(max(w.size, 1))
	}
	med, msz := median32(hs), median32(sizes)
	u := make([][4]float32, n)
	first, last := map[int]string{}, map[int]string{}
	lineMin, lineMax := map[int]int{}, map[int]int{}
	lineSegs := map[int]map[int]bool{}
	for i, w := range words {
		b := w.box
		u[i] = [4]float32{b[0] / med, b[1] / med, b[2] / med, b[3] / med}
		if w.pos == 0 {
			first[w.seg] = w.text
		}
		if w.pos == w.nseg-1 {
			last[w.seg] = w.text
		}
		if k, ok := lineMin[w.line]; !ok || b[0] < words[k].box[0] {
			lineMin[w.line] = i
		}
		if k, ok := lineMax[w.line]; !ok || b[0] >= words[k].box[0] {
			lineMax[w.line] = i
		}
		if lineSegs[w.line] == nil {
			lineSegs[w.line] = map[int]bool{}
		}
		lineSegs[w.line][w.seg] = true
	}
	for i, w := range words {
		f := g.feats[i*nFeat : (i+1)*nFeat]
		b := w.box
		f[0], f[1], f[2], f[3] = b[0]/W, b[1]/H, b[2]/W, b[3]/H
		f[4], f[5] = (b[0]+b[2])/(2*W), (b[1]+b[3])/(2*H)
		f[6], f[7] = (b[2]-b[0])/W, log32(hs[i]/med)
		f[8], f[9] = log32(sizes[i]/msz), float32(float64(med)/float64(H)*50)
		f[11] = 1 // upright
		f[15] = 1 // read by OCR
		f[16] = float32(flag(b[3] < float32(0.08*float64(H))))
		f[17] = float32(flag(b[1] > float32(0.92*float64(H))))
		f[18] = float32(flag(W > H))
		for k, v := range textFeatures(w.text) {
			f[19+k] = float32(v)
		}
		f[33], f[34] = float32(flag(w.pos == 0)), float32(flag(w.pos == w.nseg-1))
		f[35] = float32(math.Log1p(float64(w.nseg)) / 3)
		t := first[w.seg]
		f[36], f[37] = float32(flag(isBullet(t))), float32(flag(enumCue.MatchString(t)))
		f[38], f[39] = float32(flag(captionCue.MatchString(t))), float32(flag(strings.HasSuffix(last[w.seg], ".")))
		f[40] = float32(float64(w.pos) / float64(max(w.nseg-1, 1)))
		f[41], f[42] = float32(flag(lineMin[w.line] == i)), float32(flag(lineMax[w.line] == i))
		f[43] = float32(math.Log1p(float64(len(lineSegs[w.line]))) / 2)
		g.ids[i] = shapeID(w.text, 8)
	}
	var kind []float32
	g.nb, g.nbm, kind = neighbours(u)
	g.edges = make([]float32, n*kAll*nEdge)
	gap := widestGaps(u, words)
	scale := func(r [][4]float32) [][4]float32 {
		out := make([][4]float32, len(r))
		for i, q := range r {
			out[i] = [4]float32{q[0] / med, q[1] / med, q[2] / med, q[3] / med}
		}
		return out
	}
	var h, v [][4]float32
	if rules != nil {
		h, v = scale(rules.hr), scale(rules.vr)
		ruleFeatures(g.feats, u, h, v)
	}
	for i := range n {
		for k := range kAll {
			at := i*kAll + k
			if g.nbm[at] == 0 {
				continue
			}
			j := int(g.nb[at])
			e := g.edges[at*nEdge : (at+1)*nEdge]
			a, b := u[i], u[j]
			cxa, cya, cxb, cyb := (a[0]+a[2])/2, (a[1]+a[3])/2, (b[0]+b[2])/2, (b[1]+b[3])/2
			ox := min(a[2], b[2]) - max(a[0], b[0])
			oy := min(a[3], b[3]) - max(a[1], b[1])
			wmin := max(min(a[2]-a[0], b[2]-b[0]), 0.3)
			hmin := max(min(a[3]-a[1], b[3]-b[1]), 0.3)
			same := words[i].line == words[j].line
			e[0], e[1] = signedLog(cxb-cxa), signedLog(cyb-cya)
			e[2], e[3] = min(max(ox/wmin, -3), 1), min(max(oy/hmin, -3), 1)
			e[4], e[5] = signedLog(b[0]-a[2]), signedLog(b[1]-a[3])
			e[6], e[7] = signedLog(b[0]-a[0]), signedLog(b[2]-a[2])
			e[8] = float32(flag(same))
			e[9] = float32(flag(words[i].seg == words[j].seg))
			e[10] = log32((sizes[j] / msz) / (sizes[i] / msz))
			e[11] = 1 // neither is bold
			copy(e[12:15], kind[at*3:at*3+3])
			e[15] = -1
			if same {
				e[15] = log1p32(gap(i, j))
			}
			e[16], e[17] = ruleBetween(a, b, h, v)
		}
	}
	return g
}

// ruleFeatures marks the rules near each word.
func ruleFeatures(feats []float32, u, hr, vr [][4]float32) {
	for i, a := range u {
		f := feats[i*nFeat+44 : (i+1)*nFeat]
		f[6] = 1
		cx, cy := (a[0]+a[2])/2, (a[1]+a[3])/2
		w := max(a[2]-a[0], 0.1)
		cols, rows := 0, 0
		for _, r := range hr {
			ry := (r[1] + r[3]) / 2
			span := min(a[2], r[2])-max(a[0], r[0]) > 0.5*w
			up, down := a[1]-ry, ry-a[3]
			if span && up > -0.3 && up < 3 {
				f[0] = max(f[0], exp32(-max(up, 0)))
			}
			if span && down > -0.3 && down < 3 {
				f[1] = max(f[1], exp32(-max(down, 0)))
			}
			if r[0] <= cx && r[2] >= cx && abs32(ry-cy) < 8 {
				cols++
			}
		}
		for _, r := range vr {
			rx := (r[0] + r[2]) / 2
			span := r[1] <= cy && r[3] >= cy
			left, right := a[0]-rx, rx-a[2]
			if span && left > -0.3 && left < 6 {
				f[2] = max(f[2], exp32(-max(left, 0)/2))
			}
			if span && right > -0.3 && right < 6 {
				f[3] = max(f[3], exp32(-max(right, 0)/2))
			}
			if span {
				rows++
			}
		}
		f[4] = log1p32(float32(rows)) / 2
		f[5] = log1p32(float32(cols)) / 2
	}
}

// ruleBetween counts the rules lying between two words and spanning both.
func ruleBetween(a, b [4]float32, hr, vr [][4]float32) (across, down float32) {
	ax, ay, bx, by := (a[0]+a[2])/2, (a[1]+a[3])/2, (b[0]+b[2])/2, (b[1]+b[3])/2
	x0, x1, y0, y1 := min(ax, bx), max(ax, bx), min(ay, by), max(ay, by)
	for _, r := range hr {
		if p := (r[1] + r[3]) / 2; p > y0 && p < y1 && r[0] <= x0+0.3 && r[2] >= x1-0.3 {
			across++
		}
	}
	for _, r := range vr {
		if p := (r[0] + r[2]) / 2; p > x0 && p < x1 && r[1] <= y0+0.3 && r[3] >= y1-0.3 {
			down++
		}
	}
	return min(across/3, 1), min(down/3, 1)
}

// link is the evidence that two nodes belong together: summed probability and
// how many word pairs gave it.
type link struct {
	a, b int
	sum  float64
	n    int
}

type merge struct {
	mean float64
	a, b int
}

type merges []merge

func (m merges) Len() int { return len(m) }
func (m merges) Less(i, j int) bool {
	if m[i].mean != m[j].mean {
		return m[i].mean > m[j].mean
	}
	if m[i].a != m[j].a {
		return m[i].a < m[j].a
	}
	return m[i].b < m[j].b
}
func (m merges) Swap(i, j int) { m[i], m[j] = m[j], m[i] }
func (m *merges) Push(x any)   { *m = append(*m, x.(merge)) }
func (m *merges) Pop() any     { o := *m; v := o[len(o)-1]; *m = o[:len(o)-1]; return v }

// clusters merges two groups while the mean of the links seen between them is
// above threshold.
func clusters(n int, links []link, threshold float64) [][]int {
	type edge struct {
		sum float64
		n   int
	}
	groups := make([][]int, n)
	adj := make([]map[int]*edge, n)
	for i := range n {
		groups[i], adj[i] = []int{i}, map[int]*edge{}
	}
	add := func(x, y int, sum float64, count int) {
		e := adj[x][y]
		if e == nil {
			e = &edge{}
			adj[x][y] = e
		}
		e.sum += sum
		e.n += count
	}
	for _, l := range links {
		if l.a != l.b {
			add(l.a, l.b, l.sum, l.n)
			add(l.b, l.a, l.sum, l.n)
		}
	}
	q := &merges{}
	for a := range n {
		for b, e := range adj[a] {
			if a < b {
				*q = append(*q, merge{e.sum / float64(e.n), a, b})
			}
		}
	}
	heap.Init(q)
	for q.Len() > 0 {
		m := heap.Pop(q).(merge)
		if groups[m.a] == nil || groups[m.b] == nil {
			continue
		}
		e := adj[m.a][m.b]
		if e == nil || math.Abs(m.mean-e.sum/float64(e.n)) > 1e-9 {
			continue // stale
		}
		if m.mean <= threshold {
			break
		}
		groups[m.a] = append(groups[m.a], groups[m.b]...)
		groups[m.b] = nil
		others := make([]int, 0, len(adj[m.b]))
		for y := range adj[m.b] {
			others = append(others, y)
		}
		slices.Sort(others)
		for _, y := range others {
			if y == m.a {
				continue
			}
			e := adj[m.b][y]
			delete(adj[y], m.b)
			add(m.a, y, e.sum, e.n)
			add(y, m.a, e.sum, e.n)
		}
		adj[m.b] = nil
		delete(adj[m.a], m.b)
		for y, e := range adj[m.a] {
			heap.Push(q, merge{e.sum / float64(e.n), min(m.a, y), max(m.a, y)})
		}
	}
	return slices.DeleteFunc(groups, func(g []int) bool { return g == nil })
}

// pairs averages one edge head over both directions of each word pair, in the
// order the pairs are first seen.
func pairs(g graph, logits []float32, heads, head int) []link {
	at := map[[2]int]int{}
	var out []link
	for i := range g.n {
		for k := range kAll {
			x := i*kAll + k
			j := int(g.nb[x])
			if g.nbm[x] == 0 || j == i {
				continue
			}
			p := float32(1 / (1 + exp32(-logits[x*heads+head])))
			key := [2]int{min(i, j), max(i, j)}
			n, ok := at[key]
			if !ok {
				n = len(out)
				at[key] = n
				out = append(out, link{a: key[0], b: key[1]})
			}
			out[n].sum += float64(p)
			out[n].n++
		}
	}
	for i := range out {
		out[i].sum /= float64(out[i].n)
		out[i].n = 1
	}
	return out
}

// between gathers word links into links between the groups of those words.
func between(links []link, group []int) []link {
	at := map[[2]int]int{}
	var out []link
	for _, l := range links {
		a, b := group[l.a], group[l.b]
		if a == b {
			continue
		}
		key := [2]int{min(a, b), max(a, b)}
		n, ok := at[key]
		if !ok {
			n = len(out)
			at[key] = n
			out = append(out, link{a: key[0], b: key[1]})
		}
		out[n].sum += l.sum
		out[n].n++
	}
	return out
}

// ruling is a page's horizontal and vertical rules.
type ruling struct{ hr, vr [][4]float32 }

type wordGraph struct{ m *onnx.Model }

func openWordGraph(dir string) (*wordGraph, error) {
	m, err := onnx.LoadFile(filepath.Join(dir, "wordgraph_mt.onnx"))
	if err != nil {
		return nil, err
	}
	return &wordGraph{m}, nil
}

// network runs a model on the graph: class probabilities per word, table flags
// per word, edge logits.
func network(m *onnx.Model, g graph, task int) (cls, tab, edges []float32, err error) {
	feed := map[string]*onnx.Tensor{
		"feats": onnx.FromFloats(g.feats, 1, g.n, nFeat),
		"ids":   onnx.FromInts(g.ids, 1, g.n),
		"nb":    onnx.FromInts(g.nb, 1, g.n, kAll),
		"nbm":   {DType: onnx.Bool, Shape: []int{1, g.n, kAll}, I: g.nbm},
		"ef":    onnx.FromFloats(g.edges, 1, g.n, kAll, nEdge),
	}
	mask := make([]int64, g.n)
	for i := range mask {
		mask[i] = 1
	}
	feed["mask"] = &onnx.Tensor{DType: onnx.Bool, Shape: []int{1, g.n}, I: mask}
	if slices.ContainsFunc(m.Inputs, func(v onnx.IOInfo) bool { return v.Name == "task" }) {
		feed["task"] = onnx.FromInts([]int64{int64(task)}, 1)
	}
	res, err := m.Run(feed)
	if err != nil {
		return nil, nil, nil, err
	}
	logits := res[m.Outputs[0].Name].AsFloat()
	k := len(logits) / max(g.n, 1)
	for i := range g.n {
		row := logits[i*k : (i+1)*k]
		top := slices.Max(row)
		sum := float32(0)
		for _, v := range row {
			sum += exp32(v - top)
		}
		for _, v := range row {
			cls = append(cls, exp32(v-top)/sum)
		}
	}
	return cls, res[m.Outputs[1].Name].AsFloat(), res[m.Outputs[2].Name].AsFloat(), nil
}

// bands cuts a long page into groups of about size words, between lines.
func bands(words []gword, size int) [][]int {
	all := make([]int, len(words))
	for i := range all {
		all[i] = i
	}
	if len(words) <= size {
		return [][]int{all}
	}
	slices.SortStableFunc(all, func(i, j int) int {
		if c := cmpFloat((words[i].box[1]+words[i].box[3])/2, (words[j].box[1]+words[j].box[3])/2); c != 0 {
			return c
		}
		return cmpFloat(words[i].box[0], words[j].box[0])
	})
	var out [][]int
	from, last := 0, -1
	for k, i := range all {
		if k-from >= size && words[i].line != last {
			out = append(out, all[from:k])
			from = k
		}
		last = words[i].line
	}
	return append(out, all[from:])
}

func subset(words []gword, ids []int) []gword {
	out := make([]gword, len(ids))
	for i, k := range ids {
		out[i] = words[k]
	}
	return out
}

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

// blocks groups a page's segments and labels each group.
func (w *wordGraph) blocks(segs []segment, width, height int, rules *ruling, task int) ([]block, error) {
	words := modelWords(segs)
	if len(words) == 0 {
		return nil, nil
	}
	nc := len(classes)
	cls := make([]float32, len(words)*nc)
	var links []link
	for _, ids := range bands(words, maxWords) {
		g := prepare(subset(words, ids), float32(width), float32(height), rules)
		c, _, el, err := network(w.m, g, task)
		if err != nil {
			return nil, err
		}
		for i, k := range ids {
			copy(cls[k*nc:(k+1)*nc], c[i*nc:(i+1)*nc])
		}
		for _, l := range pairs(g, el, len(el)/(g.n*kAll), 0) {
			l.a, l.b = ids[l.a], ids[l.b]
			links = append(links, l)
		}
	}
	// the segments that have words, numbered in order
	var with []int
	node := map[int]int{}
	group := make([]int, len(words))
	for i, x := range words {
		if _, ok := node[x.seg]; !ok {
			node[x.seg] = len(with)
			with = append(with, x.seg)
		}
		group[i] = node[x.seg]
	}
	segCls := make([]float32, len(segs)*nc)
	for i, x := range words {
		for c := range nc {
			segCls[x.seg*nc+c] += cls[i*nc+c]
		}
	}
	var out []block
	for _, g := range clusters(len(with), between(links, group), 0.5) {
		ids := make([]int, len(g))
		for i, k := range g {
			ids[i] = with[k]
		}
		ids = inReading(segs, ids)
		p := make([]float32, nc)
		boxes := make([][4]float32, len(ids))
		for i, s := range ids {
			boxes[i] = segs[s].box
			for c := range nc {
				p[c] += segCls[s*nc+c]
			}
		}
		p[picture] = -1 // words alone do not make a picture
		out = append(out, block{label: classLabel[argmax(p)], segs: ids, box: unionOf(boxes)})
	}
	for i, s := range segs {
		if _, ok := node[i]; !ok && strings.TrimSpace(s.text) != "" {
			out = append(out, block{label: "text", segs: []int{i}, box: s.box})
		}
	}
	return out, nil
}

func boxesOfSegments(segs []segment) [][4]float32 {
	out := make([][4]float32, len(segs))
	for i, s := range segs {
		out[i] = s.box
	}
	return out
}

func medianHeight(segs []segment) float64 {
	h := make([]float32, len(segs))
	for i, s := range segs {
		h[i] = s.box[3] - s.box[1]
	}
	return float64(median32(h))
}
