package myna

import (
	"math"
	"regexp"
	"slices"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

// OrderNet refines the reading order of a page's body blocks: it scores each
// pair for which is read first, given the order xyCut found.
const (
	orderMin    = 3
	orderMax    = 48
	orderBlock  = 31
	orderPair   = 22
	orderLabels = 10
)

var orderClass = []string{"text", "heading", "list", "caption", "footnote", "equation", "code", "table", "form", "figure"}

var (
	enumNumber = regexp.MustCompile(`^[\s\p{Z}【\[(（]*(?:例|第|题|问题|Example|Exercise|Question|Step|Q|Ex\.?)?[\s\p{Z}]*(?:(\p{Nd}{1,3})|([一二三四五六七八九十]))[\s\p{Z}]*(?:[.．、:：)）】\]题章节条课部]|[\s\p{Z}])`)
	enumLetter = regexp.MustCompile(`^[\s\p{Z}(（]*([A-Ha-h])[\s\p{Z}]*[.．、)）]`)
)

var cjkNumber = map[rune]int{'一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10}

// enumerator is the kind and value of the number a block starts with.
func enumerator(t string) (kind, value int) {
	if m := enumNumber.FindStringSubmatch(t); m != nil {
		if m[1] != "" {
			for _, r := range m[1] {
				value = value*10 + digitValue(r)
			}
			return 1, value
		}
		return 2, cjkNumber[[]rune(m[2])[0]]
	}
	if m := enumLetter.FindStringSubmatch(t); m != nil {
		return 3, int(unicode.ToUpper(rune(m[1][0]))) - 64
	}
	return 0, 0
}

func digitValue(r rune) int {
	for _, t := range unicode.Nd.R16 {
		if r >= rune(t.Lo) && r <= rune(t.Hi) {
			return int(r-rune(t.Lo)) % 10
		}
	}
	for _, t := range unicode.Nd.R32 {
		if r >= rune(t.Lo) && r <= rune(t.Hi) {
			return int(r-rune(t.Lo)) % 10
		}
	}
	return 0
}

type orderInput struct {
	boxes  [][4]float32
	labels []string
	lines  []int
	chars  []int
	size   []float64
	text   []string
	rank   []int // position of each block in xyCut's order
	W, H   float64
	unit   float64
	rtl    bool
	splits []xySplit
}

func sign(v float64) float64 {
	switch {
	case v > 0:
		return 1
	case v < 0:
		return -1
	}
	return 0
}

func clamp(v, lo, hi float64) float64 { return min(max(v, lo), hi) }

func (in orderInput) features() (f, p []float32) {
	n := len(in.boxes)
	W, H, unit := max(in.W, 1), max(in.H, 1), max(in.unit, 1)
	b := make([][4]float64, n)
	for i, q := range in.boxes {
		b[i] = [4]float64{float64(q[0]), float64(q[1]), float64(q[2]), float64(q[3])}
		if in.rtl {
			b[i][0], b[i][2] = W-b[i][2], W-b[i][0]
		}
		b[i][2], b[i][3] = max(b[i][2], b[i][0]+1), max(b[i][3], b[i][1]+1)
	}
	L, T, R, B := b[0][0], b[0][1], b[0][2], b[0][3]
	for _, q := range b {
		L, T, R, B = min(L, q[0]), min(T, q[1]), max(R, q[2]), max(B, q[3])
	}
	bw, bh := max(R-L, unit), max(B-T, unit)
	f = make([]float32, n*orderBlock)
	kind, value := make([]int, n), make([]float64, n)
	for i, q := range b {
		x0, y0, x1, y1 := q[0], q[1], q[2], q[3]
		w, h := x1-x0, y1-y0
		set := func(k int, v float64) { f[i*orderBlock+k] = float32(v) }
		for k, v := range []float64{x0 / W, y0 / H, x1 / W, y1 / H, (x0 + x1) / 2 / W, (y0 + y1) / 2 / H, w / W, h / H,
			(x0 - L) / bw, (x1 - L) / bw, (y0 - T) / bh, (y1 - T) / bh,
			math.Log(h/unit) / 4, math.Log(w/unit) / 4, math.Log1p(float64(in.lines[i])) / 3, math.Log1p(float64(in.chars[i])) / 6} {
			set(k, v)
		}
		if in.size[i] > 0 {
			set(16, clamp(math.Log(max(in.size[i], 1e-3)/unit), -2, 2))
		}
		set(17, float64(in.rank[i])/float64(max(n-1, 1)))
		k := slices.Index(orderClass, in.labels[i])
		if k < 0 {
			k = orderLabels
		}
		set(18+k, 1)
		var v int
		kind[i], v = enumerator(in.text[i])
		value[i] = float64(v)
		set(orderBlock-2, flag(kind[i] > 0))
		set(orderBlock-1, math.Log1p(value[i])/3)
	}
	p = make([]float32, n*n*orderPair)
	slog := func(v float64) float64 { return sign(v) * math.Log1p(math.Abs(v)) }
	side := make([][]bool, len(in.splits))
	other := make([][]bool, len(in.splits))
	for d, c := range in.splits {
		side[d], other[d] = make([]bool, n), make([]bool, n)
		for _, i := range c.first {
			side[d][i] = true
		}
		for _, i := range c.second {
			other[d][i] = true
		}
	}
	for i := range n {
		for j := range n {
			if i == j {
				continue
			}
			a, c := b[i], b[j]
			wa, wc, ha, hc := a[2]-a[0], c[2]-c[0], a[3]-a[1], c[3]-c[1]
			cxa, cxc, cya, cyc := (a[0]+a[2])/2, (c[0]+c[2])/2, (a[1]+a[3])/2, (c[1]+c[3])/2
			xov := (min(a[2], c[2]) - max(a[0], c[0])) / min(wa, wc)
			yov := (min(a[3], c[3]) - max(a[1], c[1])) / min(ha, hc)
			ux0, ux1 := min(a[0], c[0]), max(a[2], c[2])
			ylo, yhi := min(cya, cyc), max(cya, cyc)
			spanned := false
			for k, m := range b {
				if k != i && k != j && m[0] <= ux0+unit && m[2] >= ux1-unit && m[1] >= ylo && m[3] <= yhi {
					spanned = true
					break
				}
			}
			rank := float64(in.rank[j] - in.rank[i])
			v := p[(i*n+j)*orderPair : (i*n+j+1)*orderPair]
			for k, x := range []float64{
				(cxc - cxa) / W * 4, (cyc - cya) / H * 4, (c[0] - a[0]) / W * 4, (c[1] - a[1]) / H * 4,
				clamp(xov, -2, 1), clamp(yov, -2, 1),
				slog((c[1]-a[3])/unit) / 3, slog((c[0]-a[2])/unit) / 3, slog((c[3]-a[1])/unit) / 3, slog((c[2]-a[0])/unit) / 3,
				flag(spanned), flag(xov > 0.5), sign(rank), rank / float64(max(n, 1)) * 4,
				flag(math.Abs(rank) == 1), flag(yov > 0.5),
			} {
				v[k] = float32(x)
			}
			// the first cut that separates the pair
			for d, s := range in.splits {
				if side[d][i] && other[d][j] || other[d][i] && side[d][j] {
					v[16], v[17] = float32(flag(s.axis == 1)), float32(flag(s.axis == 0))
					v[18] = float32(math.Log1p(max(float64(s.width), 0)/unit) / 3)
					v[19] = float32(1 / float64(1+d))
					break
				}
			}
			same := kind[i] == kind[j] && kind[i] > 0
			v[20] = float32(flag(same && value[j] == value[i]+1))
			if same {
				v[21] = float32(sign(value[j] - value[i]))
			}
		}
	}
	return f, p
}

// refineOrder moves runs of blocks while the network's scores gain from it.
func refineOrder(s []float32, start []int) []int {
	order := slices.Clone(start)
	n := len(order)
	if n < 2 {
		return order
	}
	c := make([]float64, (n+1)*(n+1))
	at := func(a, b int) float64 { return c[a*(n+1)+b] }
	for range 2 * n {
		for a := range n {
			row := 0.0
			for b := range n {
				row += float64(s[order[a]*n+order[b]])
				c[(a+1)*(n+1)+b+1] = at(a, b+1) + row
			}
		}
		// a run [a, b) moves before p < a, or after q > b
		type move struct{ a, b, t int }
		var ahead, behind move
		g1, g2 := float32(math.Inf(-1)), float32(math.Inf(-1))
		for a := 0; a <= n; a++ {
			for b := a + 1; b <= n; b++ {
				for p := range a {
					if g := float32(at(b, a) - at(a, a) - at(b, p) + at(a, p)); g > g1 {
						g1, ahead = g, move{a, b, p}
					}
				}
				for q := b + 1; q <= n; q++ {
					if g := float32(at(q, b) - at(b, b) - at(q, a) + at(b, a)); g > g2 {
						g2, behind = g, move{a, b, q}
					}
				}
			}
		}
		best, which := 0.0, 0
		if float64(g1) > best+1e-6 {
			best, which = float64(g1), 1
		}
		if float64(g2) > best+1e-6 {
			which = 2
		}
		var next []int
		switch which {
		case 0:
			return order
		case 1:
			m := ahead
			next = append(append(append(append(next, order[:m.t]...), order[m.a:m.b]...), order[m.t:m.a]...), order[m.b:]...)
		case 2:
			m := behind
			next = append(append(append(append(next, order[:m.a]...), order[m.b:m.t]...), order[m.a:m.b]...), order[m.t:]...)
		}
		order = next
	}
	return order
}

// learnedOrder asks OrderNet to improve xyCut's order of the body blocks.
func (l *layoutModel) learnedOrder(body []block, segs []segment, width, height int, unit float64, rtl bool, order []int, splits []xySplit) []int {
	n := len(body)
	in := orderInput{W: float64(width), H: float64(height), unit: unit, rtl: rtl, splits: splits, rank: make([]int, n)}
	for k, i := range order {
		in.rank[i] = k
	}
	for _, b := range body {
		var texts []string
		lines := map[int]bool{}
		chars, size := 0, 0.0
		for _, i := range b.segs {
			texts = append(texts, segs[i].text)
			lines[segs[i].line] = true
			chars += len([]rune(segs[i].text))
			size += segs[i].size
		}
		joined := []rune(strings.Join(texts, " "))
		in.boxes = append(in.boxes, b.box)
		in.labels = append(in.labels, b.label)
		in.lines = append(in.lines, len(lines))
		in.chars = append(in.chars, chars)
		in.size = append(in.size, size/float64(max(len(b.segs), 1)))
		in.text = append(in.text, string(joined[:min(len(joined), 20)]))
	}
	f, p := in.features()
	res, err := l.order.Run(map[string]*onnx.Tensor{
		"F": onnx.FromFloats(f, 1, n, orderBlock),
		"P": onnx.FromFloats(p, 1, n, n, orderPair),
	})
	if err != nil {
		return order // xyCut's order stands
	}
	return refineOrder(res[l.order.Outputs[0].Name].AsFloat(), order)
}

// beside reports that p shares h's row and lies wholly on its later side.
func beside(h, p [4]float32, rtl bool) bool {
	over := min(h[3], p[3]) - max(h[1], p[1])
	if float64(over) < 0.5*float64(min(h[3]-h[1], p[3]-p[1])) {
		return false
	}
	if rtl {
		return p[2] <= h[0]+2
	}
	return p[0] >= h[2]-2
}

// headingFirst moves a heading ahead of text beside it that was read first.
func headingFirst(body []block, order []int, rtl bool) []int {
	out := slices.Clone(order)
	for _, h := range order {
		if body[h].label != "heading" {
			continue
		}
		j := slices.Index(out, h)
		k := j
		for k > 0 && body[out[k-1]].label != "heading" && beside(body[h].box, body[out[k-1]].box, rtl) {
			k--
		}
		if k < j {
			out = slices.Insert(slices.Delete(out, j, j+1), k, h)
		}
	}
	return out
}

func byTop(a, b block) int {
	if c := cmpFloat(a.box[1], b.box[1]); c != 0 {
		return c
	}
	return cmpFloat(a.box[0], b.box[0])
}

// orderBlocks puts blocks in reading order: furniture at the top first and at
// the bottom last, the body between.
func (l *layoutModel) orderBlocks(blocks []block, segs []segment, width, height int) []block {
	if len(blocks) == 0 {
		return blocks
	}
	var sizes []float64
	var tops []float32
	for _, b := range blocks {
		tops = append(tops, b.box[1])
		for _, i := range b.segs {
			sizes = append(sizes, segs[i].size)
		}
	}
	unit := 10.0
	if len(sizes) > 0 {
		unit = median(sizes)
	}
	mid := median32(tops)
	var top, bottom, body []block
	for _, b := range blocks {
		switch {
		case b.label != "page_furniture":
			body = append(body, b)
		case b.box[1] < mid:
			top = append(top, b)
		default:
			bottom = append(bottom, b)
		}
	}
	texts := make([]string, len(segs))
	for i, s := range segs {
		texts[i] = s.text
	}
	rtl := mostlyRTL(texts)
	var order []int
	var splits []xySplit
	if len(body) > 0 {
		boxes := make([][4]float32, len(body))
		for i, b := range body {
			boxes[i] = b.box
		}
		order = xyCut(boxes, unit, rtl, &splits)
	}
	if len(body) >= orderMin && len(body) <= orderMax {
		order = l.learnedOrder(body, segs, width, height, unit, rtl, order, splits)
	}
	order = headingFirst(body, order, rtl)
	var seq []block
	for _, i := range order {
		seq = append(seq, body[i])
	}
	slices.SortStableFunc(top, byTop)
	slices.SortStableFunc(bottom, byTop)

	// a running head beside a heading is read just after it
	var keep []block
	after := map[int][]block{}
	for _, f := range top {
		at := slices.IndexFunc(seq, func(h block) bool { return h.label == "heading" && beside(h.box, f.box, rtl) })
		if at < 0 {
			keep = append(keep, f)
		} else {
			after[at] = append(after[at], f)
		}
	}
	out := keep
	for i, b := range seq {
		out = append(out, b)
		out = append(out, after[i]...)
	}
	return append(out, bottom...)
}
