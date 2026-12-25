package myna

import (
	"image"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

const (
	mirrorRTL   = 0.55 // share of right-to-left letters that calls for a mirrored pass
	handShare   = 0.3  // lines the handwriting reader may replace and layout still see L's text
	rowsegRows  = 2
	gridRules   = 3
	gridCrosses = 6
)

var (
	// amount is a number as tables print them.
	amount       = regexp.MustCompile(`^[\(\[]?[-+−–<>≤≥~±]?\$?\p{Nd}[\p{Nd},.\s]*%?[\)\]]?[*†‡a-z]?$`)
	listMark     = regexp.MustCompile(`^\s*([•·▪●○■□◆◇►▶➢➤✓✔\-–—*»«&e]|\(?\p{Nd}{1,2}[.)、．]|\(\p{Nd}{1,2}\)|[①-⑳]|[A-Ha-h][.)、．]|\([A-Ha-h]\)|[一二三四五六七八九十]+[、.．])\s*$`)
	captionStart = regexp.MustCompile(`(?i)^\s*(table|tab\.|tbl\.|figure|fig\.|source|note|notes|\*|表|图|圖)`)
	tableRow     = regexp.MustCompile(`(?s)<tr>(.*?)</tr>`)
	tableCell    = regexp.MustCompile(`(?s)<t[dh]([^>]*)>(.*?)</t[dh]>`)
	cellSpan     = regexp.MustCompile(`colspan="(\d+)"`)
	anyTag       = regexp.MustCompile(`<[^>]+>`)
)

// layoutModel holds the networks that arrange a page's lines.
type layoutModel struct {
	graph    *wordGraph // blocks
	tabGraph *onnx.Model
	tab      *onnx.Model
	order    *onnx.Model // reading order
}

func openLayout(dir string) (*layoutModel, error) {
	g, err := openWordGraph(dir)
	if err != nil {
		return nil, err
	}
	l := &layoutModel{graph: g}
	if l.tabGraph, err = onnx.LoadFile(filepath.Join(dir, "wordgraph_tab.onnx")); err != nil {
		return nil, err
	}
	if l.tab, err = onnx.LoadFile(filepath.Join(dir, "tab.onnx")); err != nil {
		return nil, err
	}
	if l.order, err = onnx.LoadFile(filepath.Join(dir, "order.onnx")); err != nil {
		return nil, err
	}
	return l, nil
}

func itoa(n int) string { return strconv.Itoa(n) }

// spacedWords is the segment with its words as written apart.
func spacedWords(s segment) segment {
	if s.spaced != nil {
		s.words = s.spaced
	}
	return s
}

func pick(segs []segment, ids []int) []segment {
	out := make([]segment, len(ids))
	for i, k := range ids {
		out[i] = segs[k]
	}
	return out
}

// plainCells are a table's rows of cell texts, with the column span of each.
func plainCells(html string) (rows [][]string, spans [][]int) {
	for _, r := range tableRow.FindAllStringSubmatch(html, -1) {
		var texts []string
		var span []int
		for _, c := range tableCell.FindAllStringSubmatch(r[1], -1) {
			t := anyTag.ReplaceAllString(c[2], " ")
			t = strings.NewReplacer("&lt;", "<", "&gt;", ">", "&amp;", "&").Replace(t)
			texts = append(texts, strings.TrimSpace(t))
			n := 1
			if m := cellSpan.FindStringSubmatch(c[1]); m != nil {
				n, _ = strconv.Atoi(m[1])
			}
			span = append(span, n)
		}
		rows, spans = append(rows, texts), append(spans, span)
	}
	return rows, spans
}

// tableColumns is the widest row of a table, in grid columns.
func tableColumns(html string) int {
	_, spans := plainCells(html)
	best := 0
	for _, row := range spans {
		n := 0
		for _, s := range row {
			n += s
		}
		best = max(best, n)
	}
	return best
}

// listLike reports a table read from a list: markers down the first column and
// prose in the last.
func listLike(html string) bool {
	all, _ := plainCells(html)
	var cells [][]string
	for _, c := range all {
		if slices.ContainsFunc(c, func(s string) bool { return s != "" }) {
			cells = append(cells, c)
		}
	}
	if len(cells) == 0 || slices.ContainsFunc(cells, func(c []string) bool { return len(c) > 3 }) {
		return false
	}
	firsts, marks, lasts, prose := 0, 0, 0, 0
	for _, c := range cells {
		if len(c) < 2 {
			continue
		}
		if c[0] != "" {
			firsts++
			if listMark.MatchString(c[0]) {
				marks++
			}
		}
		lasts++
		prose += len([]rune(c[len(c)-1]))
	}
	return firsts > 0 && float64(marks) >= 0.7*float64(firsts) && float64(prose)/float64(max(1, lasts)) >= 20
}

// oneLineRows reports segments that form rows with nothing side by side.
func oneLineRows(segs []segment, ids []int) bool {
	bs := boxesOfSegments(pick(segs, ids))
	slices.SortStableFunc(bs, func(a, b [4]float32) int { return cmpFloat((a[1]+a[3])/2, (b[1]+b[3])/2) })
	type row struct {
		y0, y1 float64
		n      int
	}
	var rows []row
	for _, b := range bs {
		h := max(float64(b[3]-b[1]), 1)
		at := slices.IndexFunc(rows, func(r row) bool {
			return min(float64(b[3]), r.y1)-max(float64(b[1]), r.y0) > 0.5*min(h, r.y1-r.y0)
		})
		if at < 0 {
			rows = append(rows, row{float64(b[1]), float64(b[3]), 1})
			continue
		}
		r := &rows[at]
		r.n++
		r.y0, r.y1 = min(r.y0, float64(b[1])), max(r.y1, float64(b[3]))
	}
	return len(rows) >= rowsegRows && !slices.ContainsFunc(rows, func(r row) bool { return r.n != 1 })
}

// bulletList reports a two-column table that is bullets beside running text.
func bulletList(html string) bool {
	rows, _ := plainCells(html)
	if len(rows) < 2 {
		return false
	}
	total := 0
	for _, c := range rows {
		if len(c) != 2 || len([]rune(c[0])) > 2 || strings.ContainsFunc(c[0], isDigitRune) {
			return false
		}
		total += len([]rune(c[1]))
	}
	return float64(total)/float64(len(rows)) >= 25
}

func rtlShare(segs []segment) float64 {
	n, r := 0, 0
	for _, s := range segs {
		for _, c := range s.text {
			if unicode.IsLetter(c) {
				n++
				if c >= 0x0590 && c <= 0x08ff || c >= 0xfb1d && c <= 0xfdff || c >= 0xfe70 && c <= 0xfeff {
					r++
				}
			}
		}
	}
	return float64(r) / float64(max(1, n))
}

func mirrored(segs []segment, width int) []segment {
	box := func(b [4]float32) [4]float32 {
		return [4]float32{float32(width) - b[2], b[1], float32(width) - b[0], b[3]}
	}
	words := func(w []word) []word {
		if w == nil {
			return nil
		}
		out := make([]word, len(w))
		for i, v := range w {
			out[i] = word{box(v.box), v.text}
		}
		return out
	}
	out := slices.Clone(segs)
	for i := range out {
		out[i].box, out[i].words, out[i].spaced = box(out[i].box), words(out[i].words), words(out[i].spaced)
	}
	return out
}

func flipImage(g *image.Gray) *image.Gray {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	out := image.NewGray(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			out.Pix[y*out.Stride+x] = g.Pix[y*g.Stride+w-1-x]
		}
	}
	return out
}

func segmentRules(g *image.Gray, segs []segment) *ruling {
	hr, vr := findRules(g, medianHeight(segs), boxesOfSegments(segs))
	return &ruling{hr, vr}
}

// group is one pass of the block model.
func (l *layoutModel) group(g *image.Gray, segs []segment, cjk bool) ([]block, error) {
	if len(segs) == 0 {
		return nil, nil
	}
	task := taskPage
	if cjk {
		task = taskCJK
	}
	return l.graph.blocks(segs, g.Rect.Dx(), g.Rect.Dy(), segmentRules(g, segs), task)
}

// arrange groups a page's segments. On a right-to-left page each block takes
// the label most of its segments get on the page mirrored.
func (l *layoutModel) arrange(g *image.Gray, segs []segment, cjk bool) ([]block, error) {
	blocks, err := l.group(g, segs, cjk)
	if err != nil || len(segs) == 0 || rtlShare(segs) < mirrorRTL {
		return blocks, err
	}
	other, err := l.group(flipImage(g), mirrored(segs, g.Rect.Dx()), cjk)
	if err != nil {
		return nil, err
	}
	label := map[int]string{}
	for _, b := range other {
		for _, i := range b.segs {
			label[i] = b.label
		}
	}
	for k, b := range blocks {
		var seen []string
		count := map[string]int{}
		for _, i := range b.segs {
			if v, ok := label[i]; ok {
				if count[v] == 0 {
					seen = append(seen, v)
				}
				count[v]++
			}
		}
		best := 0
		for _, v := range seen {
			if count[v] > best {
				best, blocks[k].label = count[v], v
			}
		}
	}
	return blocks, nil
}

func rest(segs []segment, b block, taken func(int) bool) (block, bool) {
	var left []int
	for _, i := range b.segs {
		if !taken(i) {
			left = append(left, i)
		}
	}
	if len(left) == len(b.segs) {
		return b, true
	}
	if len(left) == 0 {
		return block{}, false
	}
	return block{label: b.label, segs: left, box: unionOf(boxesOfSegments(pick(segs, left))), html: b.html}, true
}

// addTables puts the tables another pass found into the page's blocks.
func addTables(blocks, other []block, segs []segment) []block {
	var tabs []block
	taken := map[int]bool{}
	for _, b := range other {
		if b.label == "table" {
			tabs = append(tabs, b)
			for _, i := range b.segs {
				taken[i] = true
			}
		}
	}
	if len(tabs) == 0 {
		return blocks
	}
	var out []block
	placed := make([]bool, len(tabs))
	for _, b := range blocks {
		for k, t := range tabs {
			if !placed[k] && slices.ContainsFunc(b.segs, func(i int) bool { return slices.Contains(t.segs, i) }) {
				out, placed[k] = append(out, t), true
			}
		}
		if r, ok := rest(segs, b, func(i int) bool { return taken[i] }); ok {
			out = append(out, r)
		}
	}
	for k, t := range tabs {
		if !placed[k] {
			out = append(out, t)
		}
	}
	return out
}

func oneLine(segs []segment, ids []int) bool {
	var h []float32
	lo, hi := float32(0), float32(0)
	for k, i := range ids {
		b := segs[i].box
		y := (b[1] + b[3]) / 2
		if k == 0 {
			lo, hi = y, y
		}
		lo, hi = min(lo, y), max(hi, y)
		h = append(h, max(b[3]-b[1], 1))
	}
	return float64(hi-lo) < 0.6*float64(median32(h))
}

// glueHeads joins to a table the header row read as a block of its own just
// above it.
func glueHeads(blocks []block, segs []segment) []block {
glued:
	for {
		for t := range blocks {
			if blocks[t].label != "table" {
				continue
			}
			tx0, ty0, tx1 := float64(blocks[t].box[0]), float64(blocks[t].box[1]), float64(blocks[t].box[2])
			tw := max(tx1-tx0, 1)
			for k, b := range blocks {
				if k == t || b.label != "table" && b.label != "text" && b.label != "heading" || len(b.segs) == 0 {
					continue
				}
				bx0, by1, bx1 := float64(b.box[0]), float64(b.box[3]), float64(b.box[2])
				var hs []float32
				var texts []string
				for _, i := range b.segs {
					hs = append(hs, max(segs[i].box[3]-segs[i].box[1], 1))
					texts = append(texts, segs[i].text)
				}
				h := float64(median32(hs))
				gap, reach := ty0-by1, 1.5
				if b.label == "table" {
					reach = 2.5
				}
				if gap < -0.3*h || gap > reach*h || bx0 < tx0-0.02*tw || bx1 > tx1+0.02*tw || !oneLine(segs, b.segs) {
					continue
				}
				txt := strings.TrimSpace(strings.Join(texts, " "))
				ok := bx1-bx0 >= 0.5*tw
				if b.label != "table" {
					ok = len(strings.Fields(txt)) <= 8 && !captionStart.MatchString(txt) && bx0 > tx0+0.08*tw &&
						math.Abs((bx0+bx1)/2-(tx0+tx1)/2) > 0.10*tw
				}
				if !ok {
					continue
				}
				blocks[t].segs = append(slices.Clone(b.segs), blocks[t].segs...)
				blocks[t].box = unionOf([][4]float32{blocks[t].box, b.box})
				blocks = slices.Delete(blocks, k, k+1)
				continue glued
			}
		}
		return blocks
	}
}

// gridRegions are the boxes of connected sets of crossing rules.
func gridRegions(r *ruling, unit float64) [][4]float32 {
	nh, nv := len(r.hr), len(r.vr)
	if nh < gridRules || nv < gridRules {
		return nil
	}
	tol := float32(max(0.6*unit, 3))
	parent := make([]int, nh+nv)
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(a int) int {
		for parent[a] != a {
			parent[a] = parent[parent[a]]
			a = parent[a]
		}
		return a
	}
	cross := func(i, j int) bool {
		h, v := r.hr[i], r.vr[j]
		vx, hy := (v[0]+v[2])/2, (h[1]+h[3])/2
		return vx >= h[0]-tol && vx <= h[2]+tol && hy >= v[1]-tol && hy <= v[3]+tol
	}
	for i := range nh {
		for j := range nv {
			if cross(i, j) {
				parent[find(i)] = find(nh + j)
			}
		}
	}
	parts := map[int][]int{}
	var order []int
	for k := range nh + nv {
		root := find(k)
		if parts[root] == nil {
			order = append(order, root)
		}
		parts[root] = append(parts[root], k)
	}
	var out [][4]float32
	for _, root := range order {
		var hi, vi []int
		var boxes [][4]float32
		for _, k := range parts[root] {
			if k < nh {
				hi = append(hi, k)
				boxes = append(boxes, r.hr[k])
			} else {
				vi = append(vi, k-nh)
				boxes = append(boxes, r.vr[k-nh])
			}
		}
		crosses := 0
		for _, i := range hi {
			for _, j := range vi {
				if cross(i, j) {
					crosses++
				}
			}
		}
		if len(hi) >= gridRules && len(vi) >= gridRules && crosses >= gridCrosses {
			out = append(out, unionOf(boxes))
		}
	}
	return out
}

// growGrids makes one table of everything inside a ruled grid of which only
// fragments were taken for a table.
func (l *layoutModel) growGrids(blocks []block, segs []segment, g *image.Gray) ([]block, error) {
	if len(segs) == 0 {
		return blocks, nil
	}
	unit := medianHeight(segs)
	rules := segmentRules(g, segs)
	tabular := func(ids []int) (bool, error) {
		h, err := l.table(spacedAll(pick(segs, ids)))
		return h != "" && tableColumns(h) >= 2 && !listLike(h), err
	}
	for _, q := range gridRegions(rules, unit) {
		share := func(b [4]float32) float64 {
			ix := max(0, float64(min(q[2], b[2]))-float64(max(q[0], b[0])))
			iy := max(0, float64(min(q[3], b[3]))-float64(max(q[1], b[1])))
			return ix * iy / max(1, float64((b[2]-b[0])*(b[3]-b[1])))
		}
		found, whole := false, false
		for _, b := range blocks {
			if b.label != "table" || share(b.box) <= 0.5 {
				continue
			}
			found = true
			ok, err := tabular(b.segs)
			if err != nil {
				return nil, err
			}
			whole = whole || ok
		}
		if !found || whole {
			continue
		}
		gw, gh := float64(q[2]-q[0]), float64(q[3]-q[1])
		nv, nh := 0, 0
		for _, r := range rules.vr {
			if x := (r[0] + r[2]) / 2; x >= q[0]-2 && x <= q[2]+2 && float64(min(q[3], r[3])-max(q[1], r[1])) >= 0.5*gh {
				nv++
			}
		}
		for _, r := range rules.hr {
			if y := (r[1] + r[3]) / 2; y >= q[1]-2 && y <= q[3]+2 && float64(min(q[2], r[2])-max(q[0], r[0])) >= 0.5*gw {
				nh++
			}
		}
		if nv < 3 || nh < 3 {
			continue
		}
		tol := float32(0.3 * unit)
		var inside []int
		in := map[int]bool{}
		for i, s := range segs {
			cx, cy := (s.box[0]+s.box[2])/2, (s.box[1]+s.box[3])/2
			if cx >= q[0]-tol && cx <= q[2]+tol && cy >= q[1]-tol && cy <= q[3]+tol {
				inside = append(inside, i)
				in[i] = true
			}
		}
		if len(inside) == 0 || slices.ContainsFunc(blocks, func(b block) bool {
			return b.label == "table" && !slices.ContainsFunc(inside, func(i int) bool { return !slices.Contains(b.segs, i) })
		}) {
			continue
		}
		ok, err := tabular(inside)
		if err != nil {
			return nil, err
		}
		if !ok {
			continue
		}
		var out []block
		placed := false
		for _, b := range blocks {
			if !placed && slices.ContainsFunc(b.segs, func(i int) bool { return in[i] }) {
				out, placed = append(out, block{label: "table", segs: inside, box: q}), true
			}
			if r, ok := rest(segs, b, func(i int) bool { return in[i] }); ok {
				out = append(out, r)
			}
		}
		blocks = out
	}
	return blocks, nil
}

func spacedAll(segs []segment) []segment {
	for i := range segs {
		segs[i] = spacedWords(segs[i])
	}
	return segs
}

// writeTables gives each table block its HTML; one whose structure cannot be
// read, or that comes out as one column, becomes text.
func (l *layoutModel) writeTables(blocks []block, segs []segment) error {
	for i := range blocks {
		b := &blocks[i]
		if b.label != "table" {
			continue
		}
		h, err := l.table(spacedAll(pick(segs, b.segs)))
		if err != nil {
			return err
		}
		if h != "" && tableColumns(h) >= 2 && oneLineRows(segs, b.segs) {
			h = ""
		}
		switch {
		case h != "" && tableColumns(h) >= 2 && !listLike(h):
			b.html = h
		case h != "" && listLike(h):
			b.label = "list"
		default:
			b.label = "text"
		}
		if b.label == "table" && bulletList(b.html) {
			b.label, b.html = "text", ""
		}
	}
	return nil
}

// blocks arranges an upright page's segments into labelled blocks, tables
// written out. Segments in tables are left with L's reading.
func (l *layoutModel) blocks(g *image.Gray, segs []segment) ([]block, error) {
	return l.tableBlocks(g, segs, true)
}

// tableBlocks is blocks with the label clean-ups optional, for tests.
func (l *layoutModel) tableBlocks(g *image.Gray, segs []segment, clean bool) ([]block, error) {
	// layout sees L's reading of the lines the handwriting reader took over,
	// unless the page is mostly handwriting
	alts := 0
	for _, s := range segs {
		if s.alt != "" {
			alts++
		}
	}
	held := map[int]segment{}
	if alts > 0 && float64(alts) <= handShare*float64(max(len(segs), 1)) {
		for i := range segs {
			if segs[i].alt != "" {
				held[i] = segs[i]
				segs[i].text, segs[i].words = segs[i].alt, segs[i].altW
			}
		}
	}
	cjk := slices.ContainsFunc(segs, func(s segment) bool { return s.spaced != nil })
	out, err := l.arrange(g, segs, cjk)
	if err != nil {
		return nil, err
	}
	if alts > len(held) && !cjk && len(held) == 0 {
		// a handwriting page keeps H's text, but takes its tables from L's
		other := slices.Clone(segs)
		for i := range other {
			if other[i].alt != "" {
				other[i].text, other[i].words = other[i].alt, other[i].altW
			}
		}
		tabs, err := l.arrange(g, other, cjk)
		if err != nil {
			return nil, err
		}
		out = addTables(out, tabs, segs)
	}
	if clean {
		out = relabel(out, segs, g.Rect.Dy())
	}
	out = glueHeads(out, segs)
	if slices.ContainsFunc(out, func(b block) bool { return b.label == "table" }) {
		if out, err = l.growGrids(out, segs, g); err != nil {
			return nil, err
		}
	}
	if err := l.writeTables(out, segs); err != nil {
		return nil, err
	}
	inTable := map[int]bool{}
	for _, b := range out {
		if b.label == "table" {
			for _, i := range b.segs {
				inTable[i] = true
			}
		}
	}
	for i, s := range held {
		if !inTable[i] {
			segs[i] = s
		}
	}
	return out, nil
}
