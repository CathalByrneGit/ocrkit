// Package doc turns raw OCR lines into structured documents (blocks, tables,
// headings), and renders them as text, Markdown or JSON.
package doc

import (
	"math"
	"regexp"
	"sort"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Block types.
const (
	Heading   = "heading"
	Paragraph = "paragraph"
	List      = "list"
	Table     = "table"
)

// Block is a logical unit of a page.
type Block struct {
	Type  string `json:"type"`
	Level int    `json:"level,omitempty"` // heading level 1-3
	// Kind is the element type a structure model gave the block (Pleias:
	// title, header, footnote, field, image, ...), when there is one.
	Kind  string     `json:"kind,omitempty"`
	Text  string     `json:"text,omitempty"`
	Items []string   `json:"items,omitempty"` // list items
	Rows  [][]string `json:"rows,omitempty"`  // table cells, first row = header
	BBox  ocr.Rect   `json:"bbox"`
	Lines []int      `json:"lines"` // indices into Page.Lines
	// Cells is set when a table came from a structure model: each cell
	// with its spans, lines and box. Rows is still the flat grid.
	Cells      []Cell `json:"cells,omitempty"`
	HeaderRows int    `json:"header_rows,omitempty"`
}

// Cell is one cell of a table read by a structure model.
type Cell struct {
	Row     int      `json:"row"`
	Col     int      `json:"col"`
	RowSpan int      `json:"row_span"`
	ColSpan int      `json:"col_span"`
	Text    string   `json:"text"`
	Lines   []int    `json:"lines"` // indices into Page.Lines
	BBox    ocr.Rect `json:"bbox"`
	Header  bool     `json:"header,omitempty"`
}

// Page is one analysed page.
type Page struct {
	Number int        `json:"page"`
	Width  int        `json:"width"`
	Height int        `json:"height"`
	Blocks []Block    `json:"blocks"`
	Lines  []ocr.Line `json:"lines"`
	Timing ocr.Timing `json:"timing"`
}

// Document is a multi-page OCR result with layout.
type Document struct {
	Source string `json:"source,omitempty"`
	Pages  []Page `json:"pages"`
}

// Analyze builds a Document from per-page OCR results.
func Analyze(results []*ocr.Result) *Document {
	d := &Document{}
	for i, r := range results {
		d.Pages = append(d.Pages, analyzePage(i+1, r))
	}
	return d
}

type cell struct {
	text  string
	bbox  ocr.Rect
	lines []int
}

type row struct {
	cells []cell
	bbox  ocr.Rect
	lines []int
}

func (r *row) h() float64 { return r.bbox.H() }

func analyzePage(num int, res *ocr.Result) Page {
	p := Page{Number: num, Width: res.Width, Height: res.Height, Lines: res.Lines, Timing: res.Timing}
	if len(res.Lines) == 0 {
		p.Blocks = []Block{}
		return p
	}
	heights := make([]float64, len(res.Lines))
	for i, l := range res.Lines {
		heights[i] = l.BBox.H()
	}
	medH := median(heights)
	for _, region := range splitColumns(res.Lines, float64(res.Width)) {
		rows := buildRows(res.Lines, region, medH)
		p.Blocks = append(p.Blocks, buildBlocks(rows, medH)...)
	}
	return p
}

// splitColumns detects a two-column layout and returns line index groups in
// reading order. Full-width lines split the page into horizontal bands.
func splitColumns(lines []ocr.Line, pageW float64) [][]int {
	all := make([]int, len(lines))
	for i := range all {
		all[i] = i
	}
	if len(lines) < 8 || pageW <= 0 {
		return [][]int{all}
	}
	bestX, bestCross := -1.0, len(lines)
	for f := 0.30; f <= 0.70; f += 0.01 {
		x := f * pageW
		cross, left, right := 0, 0, 0
		var lw, rw []float64
		for _, l := range lines {
			switch {
			case l.BBox.X0 < x && l.BBox.X1 > x:
				cross++
			case l.BBox.X1 <= x:
				left++
				lw = append(lw, l.BBox.W())
			default:
				right++
				rw = append(rw, l.BBox.W())
			}
		}
		n := len(lines)
		if left < n*3/10 || right < n*3/10 || cross > n/10 {
			continue
		}
		// columns of prose: lines on both sides are reasonably wide
		if median(lw) < 0.22*pageW || median(rw) < 0.22*pageW {
			continue
		}
		if cross < bestCross {
			bestX, bestCross = x, cross
		}
	}
	if bestX < 0 {
		return [][]int{all}
	}
	var crossing []int
	for _, i := range all {
		if lines[i].BBox.X0 < bestX && lines[i].BBox.X1 > bestX {
			crossing = append(crossing, i)
		}
	}
	sort.Slice(crossing, func(a, b int) bool { return lines[crossing[a]].BBox.Y0 < lines[crossing[b]].BBox.Y0 })
	var regions [][]int
	prevY := math.Inf(-1)
	emit := func(limit float64) {
		var left, right []int
		for _, i := range all {
			l := lines[i].BBox
			if l.X0 < bestX && l.X1 > bestX {
				continue
			}
			if cy := l.CY(); cy > prevY && cy <= limit {
				if l.X1 <= bestX {
					left = append(left, i)
				} else {
					right = append(right, i)
				}
			}
		}
		if len(left) > 0 {
			regions = append(regions, left)
		}
		if len(right) > 0 {
			regions = append(regions, right)
		}
	}
	for _, c := range crossing {
		emit(lines[c].BBox.CY())
		regions = append(regions, []int{c})
		prevY = lines[c].BBox.CY()
	}
	emit(math.Inf(1))
	return regions
}

func buildRows(lines []ocr.Line, idx []int, medH float64) []*row {
	sorted := append([]int(nil), idx...)
	sort.Slice(sorted, func(a, b int) bool { return lines[sorted[a]].BBox.CY() < lines[sorted[b]].BBox.CY() })
	var rows []*row
	for _, i := range sorted {
		b := lines[i].BBox
		var target *row
		// look back a few rows for vertical overlap
		for k := len(rows) - 1; k >= 0 && k >= len(rows)-3; k-- {
			r := rows[k]
			ov := math.Min(r.bbox.Y1, b.Y1) - math.Max(r.bbox.Y0, b.Y0)
			if ov >= 0.5*math.Min(r.h(), b.H()) && !overlapsX(lines, r, b) {
				target = r
				break
			}
		}
		if target == nil {
			rows = append(rows, &row{bbox: b, lines: []int{i}})
			continue
		}
		target.lines = append(target.lines, i)
		target.bbox = target.bbox.Union(b)
	}
	sort.Slice(rows, func(a, b int) bool { return rows[a].bbox.Y0 < rows[b].bbox.Y0 })
	for _, r := range rows {
		sort.Slice(r.lines, func(a, b int) bool { return lines[r.lines[a]].BBox.X0 < lines[r.lines[b]].BBox.X0 })
		gapLimit := 1.2 * math.Max(medH, r.h()*0.8)
		for _, i := range r.lines {
			l := lines[i]
			if n := len(r.cells); n > 0 && l.BBox.X0-r.cells[n-1].bbox.X1 < gapLimit {
				c := &r.cells[n-1]
				c.text += " " + l.Text
				c.bbox = c.bbox.Union(l.BBox)
				c.lines = append(c.lines, i)
				continue
			}
			r.cells = append(r.cells, cell{text: l.Text, bbox: l.BBox, lines: []int{i}})
		}
	}
	return rows
}

func overlapsX(lines []ocr.Line, r *row, b ocr.Rect) bool {
	for _, i := range r.lines {
		o := lines[i].BBox
		if math.Min(o.X1, b.X1)-math.Max(o.X0, b.X0) > 0.3*math.Min(o.W(), b.W()) {
			return true
		}
	}
	return false
}

var listRe = regexp.MustCompile(`^\s*([•●▪◦‣■□➢►\-\*–·]|\(?\d{1,3}[.)]|\(?[a-zA-Z][.)])\s+`)

func buildBlocks(rows []*row, medH float64) []Block {
	var blocks []Block
	// typical inter-line gap for paragraph detection
	var gaps []float64
	for i := 1; i < len(rows); i++ {
		if g := rows[i].bbox.Y0 - rows[i-1].bbox.Y1; g > -medH {
			gaps = append(gaps, math.Max(0, g))
		}
	}
	typGap := median(gaps)
	paraBreak := typGap*1.6 + 0.25*medH
	regionW := 0.0
	for _, r := range rows {
		regionW = math.Max(regionW, r.bbox.W())
	}

	for i := 0; i < len(rows); {
		r := rows[i]
		// --- tables: consecutive multi-cell rows
		if len(r.cells) >= 2 {
			j := i + 1
			runGap := -1.0
			for j < len(rows) && len(rows[j].cells) >= 2 && rows[j].bbox.Y0-rows[j-1].bbox.Y1 < 3*medH {
				// a gap well beyond the run's spacing starts a new block
				// (an address panel followed by the line items)
				g := math.Max(0, rows[j].bbox.Y0-rows[j-1].bbox.Y1)
				if runGap >= 0 && g > math.Max(2*runGap, runGap+medH) {
					break
				}
				if runGap < 0 {
					runGap = g
				}
				j++
			}
			if j-i >= 2 {
				blocks = append(blocks, makeTable(rows[i:j]))
				i = j
				continue
			}
			// a lone multi-cell row: keep cells apart with wide spacing
			var parts []string
			for _, c := range r.cells {
				parts = append(parts, c.text)
			}
			blocks = append(blocks, Block{Type: Paragraph, Text: strings.Join(parts, "    "), BBox: r.bbox, Lines: r.lines})
			i++
			continue
		}
		text := r.cells[0].text
		// --- headings: noticeably taller than body text
		if ratio := r.h() / medH; isHeading(text, ratio) {
			lvl := 3
			if ratio >= 2.0 {
				lvl = 1
			} else if ratio >= 1.6 {
				lvl = 2
			}
			blocks = append(blocks, Block{Type: Heading, Level: lvl, Text: text, BBox: r.bbox, Lines: r.lines})
			i++
			continue
		}
		// --- lists
		if listRe.MatchString(text) {
			b := Block{Type: List, BBox: r.bbox}
			j := i
			for j < len(rows) && len(rows[j].cells) == 1 {
				t := rows[j].cells[0].text
				if j > i && rows[j].bbox.Y0-rows[j-1].bbox.Y1 > paraBreak*1.5 {
					break
				}
				if listRe.MatchString(t) {
					b.Items = append(b.Items, t)
				} else if j > i && rows[j].bbox.X0 > rows[i].bbox.X0+0.5*medH {
					// continuation line (indented)
					b.Items[len(b.Items)-1] = joinWrapped(b.Items[len(b.Items)-1], t)
				} else {
					break
				}
				b.BBox = b.BBox.Union(rows[j].bbox)
				b.Lines = append(b.Lines, rows[j].lines...)
				j++
			}
			blocks = append(blocks, b)
			i = j
			continue
		}
		// --- paragraphs
		b := Block{Type: Paragraph, Text: text, BBox: r.bbox, Lines: append([]int(nil), r.lines...)}
		j := i + 1
		for j < len(rows) && len(rows[j].cells) == 1 {
			prev, cur := rows[j-1], rows[j]
			t := cur.cells[0].text
			if cur.bbox.Y0-prev.bbox.Y1 > paraBreak || listRe.MatchString(t) ||
				cur.h()/medH >= 1.35 || math.Abs(cur.h()-prev.h()) > 0.3*math.Max(cur.h(), prev.h()) {
				break
			}
			if prev.bbox.W() >= 0.8*regionW && !isKeyValue(prev.cells[0].text) {
				b.Text = joinWrapped(b.Text, t) // soft wrap
			} else {
				b.Text += "\n" + t // hard line break
			}
			b.BBox = b.BBox.Union(cur.bbox)
			b.Lines = append(b.Lines, cur.lines...)
			j++
		}
		blocks = append(blocks, b)
		i = j
	}
	return blocks
}

// isHeading: clearly taller than body text, or a short ALL-CAPS line that is
// somewhat taller.
func isHeading(text string, ratio float64) bool {
	if utf8.RuneCountInString(text) > 100 || strings.HasSuffix(text, ".") || strings.HasSuffix(text, ",") {
		return false
	}
	if ratio >= 1.35 {
		return true
	}
	upper, letters := 0, 0
	for _, r := range text {
		if unicode.IsLetter(r) {
			letters++
			if unicode.IsUpper(r) {
				upper++
			}
		}
	}
	return ratio >= 1.15 && letters >= 3 && upper == letters && len(strings.Fields(text)) <= 8
}

func joinWrapped(a, b string) string {
	if n := len(a); n > 1 && a[n-1] == '-' {
		r, _ := utf8.DecodeLastRuneInString(a[:n-1])
		f, _ := utf8.DecodeRuneInString(b)
		if unicode.IsLetter(r) && unicode.IsLower(f) {
			return a[:n-1] + b
		}
	}
	return a + " " + b
}

var kvRe = regexp.MustCompile(`^[^:]{1,40}:\s*\S`)

func isKeyValue(s string) bool { return kvRe.MatchString(s) }

// makeTable assigns cells to columns by clustering their x-extents.
func makeTable(rows []*row) Block {
	type col struct{ x0, x1 float64 }
	var cols []col
	var all []cell
	for _, r := range rows {
		all = append(all, r.cells...)
	}
	sort.Slice(all, func(a, b int) bool { return all[a].bbox.X0 < all[b].bbox.X0 })
	for _, c := range all {
		merged := false
		for k := range cols {
			if math.Min(cols[k].x1, c.bbox.X1)-math.Max(cols[k].x0, c.bbox.X0) > 0 {
				cols[k].x0 = math.Min(cols[k].x0, c.bbox.X0)
				cols[k].x1 = math.Max(cols[k].x1, c.bbox.X1)
				merged = true
				break
			}
		}
		if !merged {
			cols = append(cols, col{c.bbox.X0, c.bbox.X1})
		}
	}
	// merging may have created overlapping columns; coalesce
	sort.Slice(cols, func(a, b int) bool { return cols[a].x0 < cols[b].x0 })
	var cc []col
	for _, c := range cols {
		if n := len(cc); n > 0 && c.x0 < cc[n-1].x1 {
			cc[n-1].x1 = math.Max(cc[n-1].x1, c.x1)
			continue
		}
		cc = append(cc, c)
	}
	colOf := func(c cell) int {
		best, bestOv := 0, math.Inf(-1)
		for k, cl := range cc {
			ov := math.Min(cl.x1, c.bbox.X1) - math.Max(cl.x0, c.bbox.X0)
			if ov > bestOv {
				best, bestOv = k, ov
			}
		}
		return best
	}
	// A header centred in a ruled cell need not overlap the left-aligned
	// values under it, so overlap alone can split one column in two. While
	// there are more columns than the widest row has cells, merge the
	// closest pair of neighbours that never hold cells of the same row.
	maxCells := 0
	for _, r := range rows {
		maxCells = max(maxCells, len(r.cells))
	}
	for len(cc) > maxCells {
		used := make([]map[int]bool, len(cc))
		for k := range used {
			used[k] = map[int]bool{}
		}
		for ri, r := range rows {
			for _, c := range r.cells {
				used[colOf(c)][ri] = true
			}
		}
		pick, gap := -1, math.Inf(1)
		for k := 0; k+1 < len(cc); k++ {
			shared := false
			for ri := range used[k] {
				if used[k+1][ri] {
					shared = true
					break
				}
			}
			if g := cc[k+1].x0 - cc[k].x1; !shared && g < gap {
				pick, gap = k, g
			}
		}
		if pick < 0 {
			break
		}
		cc[pick].x1 = math.Max(cc[pick].x1, cc[pick+1].x1)
		cc = append(cc[:pick+1], cc[pick+2:]...)
	}
	b := Block{Type: Table, BBox: rows[0].bbox}
	for _, r := range rows {
		cells := make([]string, len(cc))
		for _, c := range r.cells {
			best := colOf(c)
			if cells[best] != "" {
				cells[best] += " "
			}
			cells[best] += c.text
		}
		b.Rows = append(b.Rows, cells)
		b.BBox = b.BBox.Union(r.bbox)
		b.Lines = append(b.Lines, r.lines...)
	}
	return b
}

func median(v []float64) float64 {
	if len(v) == 0 {
		return 0
	}
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	return s[len(s)/2]
}
