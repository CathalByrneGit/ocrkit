package pleias

import (
	"math"
	"sort"
	"strconv"
	"strings"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// layout.py's RelV2Layout.assemble_page: rel2 reading order, element
// groups and classes, fields and tables, then the non-text regions.

// sep is _SEP, the separator some readers put between words.
const sep = "\x1f"

// typeMap is TYPE_MAP: classes that keep their name as an element type.
var typeMap = map[string]bool{
	"title": true, "heading": true, "header": true, "footer": true, "page_number": true,
	"handwritten_note": true, "label": true, "other": true, "footnote": true, "caption": true,
	"marginalia": true, "equation": true,
}

// pageLine is one read line, as the engine hands it to assembly.
type pageLine struct {
	BBox ocr.Rect
	Quad ocr.Quad
	Text string
	HW   bool
	Conf float64
	Emb  []float32 // base reader embedding, or nil

	PM    float64 // the router's maths score
	Maths bool    // routed as maths
	Order int     // detection order, which a handwritten page keeps
	Math  bool    // Text came from the maths reader
	Cont  bool    // read again as a formula continuing the line before
}

// assembleOpts are what stage 2 adds to assembly.
type assembleOpts struct {
	lineOrder bool // order by pageLine.Order, not the reading-order head
	// cont reads lines[i] again as formula continuations, for each i in todo.
	cont func(lines []pageLine, todo []int) error
}

// Element is one element of a page: a text block, field, table or
// non-text region. Coordinates are page pixels.
type Element struct {
	ID, Type, Ink      string
	Text, Label, Value string
	BBox               ocr.Rect
	ValueBBox          *ocr.Rect
	Lines              []int // indices into the sorted lines, in reading order
	Table              *grid
}

func logSoftmax64(x []float64) []float64 {
	m := math.Inf(-1)
	for _, v := range x {
		m = math.Max(m, v)
	}
	var s float64
	for _, v := range x {
		s += math.Exp(v - m)
	}
	ls := math.Log(s)
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = v - m - ls
	}
	return out
}

// logHingeJML is log_hinge_jml: a greedy reading order from the start and
// successor logits, penalising lines that "before" says still have lines
// to come ahead of them.
func logHingeJML(succ [][]float32, start []float32, before [][]float32, n int) []int {
	if n <= 1 {
		out := make([]int, n)
		for i := range out {
			out[i] = i
		}
		return out
	}
	viol := make([][]float64, n)
	rem := make([]float64, n)
	for i := 0; i < n; i++ {
		viol[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			if i != j {
				viol[i][j] = math.Max(0, -float64(before[i][j]))
			}
			rem[i] += viol[i][j]
		}
	}
	st := make([]float64, n)
	for i := range st {
		st[i] = float64(start[i])
	}
	lStart := logSoftmax64(st)
	lSucc := make([][]float64, n)
	for i := range lSucc {
		r := make([]float64, n+1)
		for j := range r {
			r[j] = float64(succ[i][j])
		}
		lSucc[i] = logSoftmax64(r)
	}
	argmax := func(v []float64) int {
		k := 0
		for i, x := range v {
			if x > v[k] {
				k = i
			}
		}
		return k
	}
	sc := make([]float64, n)
	for i := range sc {
		sc[i] = lStart[i] - math.Log1p(math.Max(0, rem[i]))
	}
	used := make([]bool, n)
	var order []int
	cur := argmax(sc)
	for range n {
		order = append(order, cur)
		used[cur] = true
		if len(order) == n {
			break
		}
		for i := range rem {
			rem[i] -= viol[i][cur]
		}
		for j := 0; j < n; j++ {
			if used[j] {
				sc[j] = -1e18
				continue
			}
			step := math.Max(lSucc[cur][j], lSucc[cur][n]+lStart[j])
			sc[j] = step - math.Log1p(math.Max(0, rem[j]))
		}
		cur = argmax(sc)
	}
	return order
}

func unionRect(ls []pageLine, idx []int) ocr.Rect {
	r := ls[idx[0]].BBox
	for _, i := range idx[1:] {
		b := ls[i].BBox
		r = ocr.Rect{X0: math.Min(r.X0, b.X0), Y0: math.Min(r.Y0, b.Y0), X1: math.Max(r.X1, b.X1), Y1: math.Max(r.Y1, b.Y1)}
	}
	return r
}

func joinText(ls []pageLine, idx []int) string {
	parts := make([]string, len(idx))
	for k, i := range idx {
		parts[k] = ls[i].Text
	}
	return strings.Join(parts, "\n")
}

// sortLines is assemble_page's S_ order, (round(centre y / 8), x0), cut
// to MaxLines.
func sortLines(lines []pageLine) []pageLine {
	ls := append([]pageLine(nil), lines...)
	key := func(l pageLine) float64 { return math.RoundToEven((l.BBox.Y0 + l.BBox.Y1) / 2 / 8) }
	sort.SliceStable(ls, func(a, b int) bool {
		ka, kb := key(ls[a]), key(ls[b])
		if ka != kb {
			return ka < kb
		}
		return ls[a].BBox.X0 < ls[b].BBox.X0
	})
	if len(ls) > MaxLines {
		ls = ls[:MaxLines]
	}
	return ls
}

// assemble is assemble_page. It returns the elements in reading order,
// regions placed among them by height, and the lines in the sorted order
// Element.Lines indexes.
func (m *Model) assemble(g *gray, lines []pageLine, regs []region, opts assembleOpts) ([]Element, []pageLine, error) {
	ls := sortLines(lines)
	var els []Element
	if n := len(ls); n > 0 {
		pl := make([]pline, n)
		emb := make([][]float32, n)
		for i, l := range ls {
			pl[i] = pline{BBox: l.BBox, Text: l.Text, Src: i}
			emb[i] = l.Emb
		}
		img := g.image()
		hr, vr, w, h := ruleMaps(img)
		f, bags := featuresWith(img, pl, hr, vr, w, h)
		m.mu.Lock()
		o, err := m.run(f, glyphEmb(m.gemb, m.dim, bags), emb)
		m.mu.Unlock()
		if err != nil {
			return nil, nil, err
		}
		cls := argmax(o.Cls)
		order := logHingeJML(o.Succ, o.Start, o.Before, n)
		if opts.lineOrder {
			for i := range order {
				order[i] = i
			}
			sort.SliceStable(order, func(a, b int) bool { return ls[order[a]].Order < ls[order[b]].Order })
		}
		grp := unionGroups(o.Same)
		rowp, colp := sigm(o.Row), sigm(o.Col)
		cellg := cellGroups(pl, o)
		cs, rs := argmax(o.CSpan), argmax(o.RSpan)

		if opts.cont != nil {
			if err := continueMath(ls, order, cls, grp, opts.cont); err != nil {
				return nil, nil, err
			}
		}

		var gorder []int
		by := map[int][]int{}
		for _, i := range order {
			if cls[i] == clsNoise {
				continue
			}
			if _, ok := by[grp[i]]; !ok {
				gorder = append(gorder, grp[i])
			}
			by[grp[i]] = append(by[grp[i]], i)
		}
		for k, gk := range gorder {
			idx := by[gk]
			count := map[int]int{}
			var seen []int
			for _, i := range idx {
				if count[cls[i]] == 0 {
					seen = append(seen, cls[i])
				}
				count[cls[i]]++
			}
			top := seen[0]
			for _, c := range seen[1:] {
				if count[c] > count[top] {
					top = c
				}
			}
			name := Classes[top]
			nhw := 0
			for _, i := range idx {
				if ls[i].HW {
					nhw++
				}
			}
			ink := "printed"
			if nhw == len(idx) {
				ink = "handwritten"
			} else if nhw > 0 {
				ink = "mixed"
			}
			e := Element{ID: "e" + itoa(k), Ink: ink, BBox: unionRect(ls, idx), Lines: idx}
			switch name {
			case "field_label", "field_value":
				var lab, val []int
				for _, i := range idx {
					if Classes[cls[i]] == "field_label" {
						lab = append(lab, i)
					} else {
						val = append(val, i)
					}
				}
				e.Type, e.Label, e.Value = "field", joinText(ls, lab), joinText(ls, val)
				e.Text = e.Value
				if len(lab) > 0 {
					e.Text = e.Label + ": " + e.Value
				}
				if len(val) > 0 {
					vb := unionRect(ls, val)
					e.ValueBBox = &vb
				}
			case "table_cell", "table_header":
				t := tableIn{Idx: idx, RowG: strictGroups(rowp, idx, byYX(pl)), ColG: strictGroups(colp, idx, byXY(pl)),
					CellG: map[int]int{}, Head: map[int]bool{}}
				if m.spans {
					t.CSpan, t.RSpan = map[int]int{}, map[int]int{}
				}
				for _, i := range idx {
					t.CellG[i] = cellg[i]
					t.Head[i] = cls[i] == clsTableHeader
					if m.spans {
						t.CSpan[i], t.RSpan[i] = cs[i], rs[i]
					}
				}
				e.Type, e.Text, e.Table = "table", joinText(ls, idx), build(pl, t, hr, w, h)
			default:
				e.Type = "paragraph"
				if typeMap[name] {
					e.Type = name
				}
				e.Text = joinText(ls, idx)
			}
			els = append(els, e)
		}
	}

	// non-text regions, each placed before the first element that starts
	// more than 5 (of 1000) below it
	var extra []Element
	for _, r := range regs {
		switch r.Cls {
		case "image", "signature", "barcode", "qr_code":
			ink := "printed"
			if r.Cls == "signature" {
				ink = "handwritten"
			}
			extra = append(extra, Element{ID: "r" + itoa(len(extra)), Type: r.Cls, Ink: ink, BBox: r.BBox})
		}
	}
	W, H := g.W, g.H
	sort.SliceStable(extra, func(a, b int) bool {
		ba, bb := g1000(extra[a].BBox, W, H), g1000(extra[b].BBox, W, H)
		if ba[1] != bb[1] {
			return ba[1] < bb[1]
		}
		return ba[0] < bb[0]
	})
	for _, ex := range extra {
		y := g1000(ex.BBox, W, H)[1]
		pos := len(els)
		for i, x := range els {
			if g1000(x.BBox, W, H)[1] > y+5 {
				pos = i
				break
			}
		}
		els = append(els[:pos], append([]Element{ex}, els[pos:]...)...)
	}
	for i := range els {
		els[i].Text = strings.ReplaceAll(els[i].Text, sep, " ")
		els[i].Label = strings.ReplaceAll(els[i].Label, sep, " ")
		els[i].Value = strings.ReplaceAll(els[i].Value, sep, " ")
	}
	return els, ls, nil
}

func itoa(i int) string { return strconv.Itoa(i) }

// pyRound1000 is int(round(v * 1000 / size)).
func pyRound1000(v float64, size int) int { return int(math.RoundToEven(v * 1000 / float64(size))) }

// g1000 maps a pixel box to Pleias's 0-1000 page coordinates.
func g1000(b ocr.Rect, W, H int) [4]int {
	return [4]int{pyRound1000(b.X0, W), pyRound1000(b.Y0, H), pyRound1000(b.X1, W), pyRound1000(b.Y1, H)}
}

func boxJSON(b ocr.Rect, W, H int) []any {
	g := g1000(b, W, H)
	return []any{g[0], g[1], g[2], g[3]}
}

// elementsJSON is the elements in the form of Pleias's doc["elements"].
func elementsJSON(els []Element, lines []pageLine, W, H int) []map[string]any {
	out := make([]map[string]any, 0, len(els))
	for _, e := range els {
		m := map[string]any{"id": e.ID, "type": e.Type, "bbox": boxJSON(e.BBox, W, H), "ink": e.Ink, "text": e.Text}
		switch {
		case e.Lines == nil: // a region
		case e.Type == "field":
			m["label"], m["value"] = e.Label, e.Value
			if e.ValueBBox != nil {
				m["value_bbox"] = boxJSON(*e.ValueBBox, W, H)
			}
		case e.Type == "table":
			lid := map[int]int{}
			for k, i := range e.Lines {
				lid[i] = k
			}
			t := e.Table
			cells := make([]any, 0, len(t.Cells))
			for _, c := range t.Cells {
				ln := []any{}
				for _, i := range c.Lines {
					if k, ok := lid[i]; ok {
						ln = append(ln, k)
					}
				}
				var bb any
				if !c.Empty {
					bb = boxJSON(c.BBox, W, H)
				}
				cells = append(cells, map[string]any{"row": c.Row, "col": c.Col, "row_span": c.RowSpan, "col_span": c.ColSpan,
					"text": c.Text, "lines": ln, "bbox": bb, "is_header": c.Header, "empty": c.Empty})
			}
			m["cells"], m["n_rows"], m["n_cols"] = cells, t.NRows, t.NCols
			m["header_rows"], m["has_header_row"], m["grid_ok"] = t.HeaderRows, t.HeaderRows > 0, t.OK
		default:
			ll := make([]any, 0, len(e.Lines))
			for _, i := range e.Lines {
				l := lines[i]
				q := make([]any, 4)
				for k, p := range l.Quad {
					q[k] = []any{pyRound1000(p.X, W), pyRound1000(p.Y, H)}
				}
				src := "rec"
				if l.Math {
					src = "fl"
				}
				lm := map[string]any{"bbox": boxJSON(l.BBox, W, H), "quad": q, "text": l.Text, "src": src}
				if l.Cont {
					lm["cont"] = true
				}
				ll = append(ll, lm)
			}
			m["lines"] = ll
		}
		out = append(out, m)
	}
	return out
}

// unrotate is det.py's unrotate: maps 0-1000 coordinates on the upright
// page (turned k quarter turns counter-clockwise) back to the input image.
func unrotate(v any, k int) {
	if k == 0 {
		return
	}
	f := func(x, y float64) (float64, float64) {
		switch k {
		case 1:
			return 1000 - y, x
		case 2:
			return 1000 - x, 1000 - y
		}
		return y, 1000 - x
	}
	num := func(a any) (float64, bool) {
		switch t := a.(type) {
		case int:
			return float64(t), true
		case float64:
			return t, true
		}
		return 0, false
	}
	back := func(orig any, x float64) any {
		if _, ok := orig.(int); ok {
			return int(x)
		}
		return x
	}
	switch t := v.(type) {
	case []map[string]any:
		for _, m := range t {
			unrotate(m, k)
		}
	case []any:
		for _, x := range t {
			unrotate(x, k)
		}
	case map[string]any:
		for key, x := range t {
			switch key {
			case "bbox", "value_bbox", "box_bbox":
				if b, ok := x.([]any); ok && len(b) == 4 {
					var c [4]float64
					okAll := true
					for i := range b {
						if c[i], ok = num(b[i]); !ok {
							okAll = false
						}
					}
					if okAll {
						a0, b0 := f(c[0], c[1])
						a1, b1 := f(c[2], c[3])
						t[key] = []any{back(b[0], math.Min(a0, a1)), back(b[1], math.Min(b0, b1)), back(b[2], math.Max(a0, a1)), back(b[3], math.Max(b0, b1))}
						continue
					}
				}
				unrotate(x, k)
			case "quad":
				if q, ok := x.([]any); ok {
					for i, p := range q {
						if pt, ok := p.([]any); ok && len(pt) == 2 {
							px, _ := num(pt[0])
							py, _ := num(pt[1])
							nx, ny := f(px, py)
							q[i] = []any{back(pt[0], nx), back(pt[1], ny)}
						}
					}
					continue
				}
				unrotate(x, k)
			case "page":
			default:
				unrotate(x, k)
			}
		}
	}
}
