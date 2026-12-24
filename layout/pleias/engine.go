package pleias

import (
	"fmt"
	"image"
	"math"
	"sort"
	"strings"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Engine reads pages as Pleias-OCR's PleiasOCR.predict_image does. It is
// safe for concurrent use.
type Engine struct {
	b   *Bundle
	cfg Config
	rel *Model

	// PrintedOnly reads every line as print, even when the bundle holds the
	// handwriting and maths models. Set it before the first Read.
	PrintedOnly bool

	mathOnce sync.Once
	maths    *mathReader // nil when the bundle has no maths models
	mathErr  error
}

// NewEngine makes an engine on an opened bundle, loading rel2 now and the
// other models when first used.
func NewEngine(b *Bundle) (*Engine, error) {
	// Settings whose other values this port does not implement: refuse
	// them rather than read pages differently from Pleias.
	c := b.Cfg
	switch {
	case c.RelDecoder != "log_hjml" || !c.RelBefore:
		return nil, fmt.Errorf("pleias bundle: reading-order decoder %q (rel_before %v) is not supported; only log_hjml is", c.RelDecoder, c.RelBefore)
	case c.RouteWindow != 1:
		return nil, fmt.Errorf("pleias bundle: route_window %d is not supported; only 1 is", c.RouteWindow)
	case c.DarkLine:
		return nil, fmt.Errorf("pleias bundle: dark_line is not supported")
	}
	rel, err := b.rel2()
	if err != nil {
		return nil, err
	}
	return &Engine{b: b, cfg: b.Cfg, rel: rel}, nil
}

// PageResult is one page read by the engine.
type PageResult struct {
	// Elements are Pleias's doc["elements"]: 0-1000 page coordinates.
	Elements []map[string]any
	// Markdown is Pleias's Markdown, page furniture left out.
	Markdown string
	// Page is the page as an ocrkit document page, in pixels of the input.
	Page doc.Page
	// Orient2 is the orientation vote, nil for a single-line strip.
	Orient2 *Orient2
	// Rotation is how far the page was turned upright, in degrees
	// counter-clockwise: 0, 90, 180 or 270.
	Rotation int
}

// run feeds the model named key and returns its outputs in model order.
func (e *Engine) run(key string, in ...*onnx.Tensor) ([]*onnx.Tensor, error) {
	m, err := e.b.model(key)
	if err != nil {
		return nil, err
	}
	if len(in) != len(m.Inputs) {
		return nil, fmt.Errorf("pleias %s: %d inputs, model takes %d", key, len(in), len(m.Inputs))
	}
	feed := make(map[string]*onnx.Tensor, len(in))
	for i, t := range in {
		feed[m.Inputs[i].Name] = t
	}
	res, err := m.Run(feed)
	if err != nil {
		return nil, fmt.Errorf("pleias %s: %w", key, err)
	}
	out := make([]*onnx.Tensor, len(m.Outputs))
	for i, o := range m.Outputs {
		if out[i] = res[o.Name]; out[i] == nil {
			return nil, fmt.Errorf("pleias %s: no output %s", key, o.Name)
		}
	}
	return out, nil
}

// countTextRows is _count_text_rows: how many substantial text rows are
// stacked in a short strip. Word boxes of one line count as one row, and
// specks of neighbouring lines are ignored.
func countTextRows(boxes []ocr.Rect, width int) int {
	if len(boxes) == 0 {
		return 0
	}
	maxH := math.Inf(-1)
	for _, b := range boxes {
		maxH = math.Max(maxH, b.Y1-b.Y0)
	}
	minH := math.Max(8, 0.45*maxH)
	var kept []ocr.Rect
	for _, b := range boxes {
		if b.Y1-b.Y0 >= minH {
			kept = append(kept, b)
		}
	}
	if len(kept) == 0 {
		return 0
	}
	sort.SliceStable(kept, func(a, b int) bool { return kept[a].Y0+kept[a].Y1 < kept[b].Y0+kept[b].Y1 })
	type row struct{ y0, y1, w float64 }
	var rows []*row
	for _, b := range kept {
		bh := math.Max(1, b.Y1-b.Y0)
		bw := math.Max(0, b.X1-b.X0)
		placed := false
		for _, r := range rows {
			ov := math.Min(r.y1, b.Y1) - math.Max(r.y0, b.Y0)
			if ov >= 0.20*math.Min(bh, math.Max(1, r.y1-r.y0)) {
				r.y0, r.y1, r.w = math.Min(r.y0, b.Y0), math.Max(r.y1, b.Y1), r.w+bw
				placed = true
				break
			}
		}
		if !placed {
			rows = append(rows, &row{b.Y0, b.Y1, bw})
		}
	}
	maxW := 0.0
	for _, r := range rows {
		maxW = math.Max(maxW, r.w)
	}
	n := 0
	for _, r := range rows {
		if r.w >= math.Max(0.15*float64(width), math.Max(0.18*maxW, 2.5*(r.y1-r.y0))) {
			n++
		}
	}
	return n
}

// Read reads one page: script, handwriting and single-line detection all
// automatic.
func (e *Engine) Read(img image.Image) (*PageResult, error) { return e.read(img, false) }

// ReadHandwritten reads a page known to be handwritten: lines come from
// LineNet and are read by the handwriting readers, and no line is maths.
func (e *Engine) ReadHandwritten(img image.Image) (*PageResult, error) { return e.read(img, true) }

func (e *Engine) read(img image.Image, forced bool) (*PageResult, error) {
	cfg := e.cfg
	g := toGray(Gray(img))
	inW, inH := g.W, g.H
	if g.W == 0 || g.H == 0 {
		return &PageResult{Elements: []map[string]any{}, Markdown: "\n",
			Page: doc.Page{Number: 1, Width: inW, Height: inH, Blocks: []doc.Block{}, Lines: []ocr.Line{}}}, nil
	}
	if cfg.NormDarkMicrofilm {
		g = normalizeDarkMicrofilm(g)
	}
	res := &PageResult{}
	full := ocr.Rect{X1: float64(g.W), Y1: float64(g.H)}

	var (
		boxes []ocr.Rect
		quads map[[4]float64]ocr.Quad
		regs  []region
		rotK  int
		strip bool
		err   error
	)
	if cfg.SingleLineGuard && g.H <= 420 && (float64(g.W)/float64(max(1, g.H)) >= 1.8 || g.H <= 220) {
		if boxes, quads, regs, err = e.detectPage(g, nil); err != nil {
			return nil, err
		}
		if countTextRows(boxes, g.W) <= 1 {
			strip = true
			boxes, quads, regs = []ocr.Rect{tightenStripBox(g, full)}, nil, nil
		}
	} else {
		up, k, or2, cache, err := e.orient(g)
		if err != nil {
			return nil, err
		}
		g, rotK, res.Orient2 = up, k, &or2
		if boxes, quads, regs, err = e.detectPage(g, cache); err != nil {
			return nil, err
		}
	}

	rt, err := e.route(g, boxes, strip)
	if err != nil {
		return nil, err
	}
	if !strip {
		var kb []ocr.Rect
		var kr routing
		for i, b := range boxes {
			if rt.NonText[i] {
				continue
			}
			kb = append(kb, b)
			kr.Script = append(kr.Script, rt.Script[i])
			kr.Math = append(kr.Math, rt.Math[i])
			kr.Hand = append(kr.Hand, rt.Hand[i])
			kr.NonText = append(kr.NonText, false)
		}
		kr.DocHM = rt.DocHM
		boxes, rt = kb, kr
	}

	// A handwritten page is cut into lines by LineNet, not the detector.
	var hw handPage
	if !strip && !e.PrintedOnly && e.b.Has("linenet") && (forced || float64(rt.DocHM[0]) >= cfg.HwdetT && rt.DocHM[1] < 0.5) {
		lb, crops, err := e.linePage(g)
		if err != nil {
			return nil, err
		}
		if len(lb) > 0 {
			boxes, hw.page, hw.crops = lb, true, crops
			if rt, err = e.route(g, boxes, false); err != nil {
				return nil, err
			}
		}
	}
	hw.forced = forced

	reads, _, err := e.readPage(g, boxes, quads, rt, strip, hw)
	if err != nil {
		return nil, err
	}
	var lines []pageLine
	for i, b := range boxes {
		r, ok := reads[i]
		if !ok || pyStrip(r.Text) == "" {
			continue
		}
		q, ok := quads[boxKey(b)]
		if !ok {
			q = ocr.Quad{{X: b.X0, Y: b.Y0}, {X: b.X1, Y: b.Y0}, {X: b.X1, Y: b.Y1}, {X: b.X0, Y: b.Y1}}
		}
		l := pageLine{BBox: b, Quad: q, Text: pyStrip(r.Text), HW: r.HW, Conf: r.Conf, Emb: r.Emb, Order: i}
		if i < len(rt.Math) {
			l.PM = float64(rt.Math[i])
			l.Maths = l.PM >= 0.5 || argmaxRow(rt.Script[i][:]) == 4
		}
		lines = append(lines, l)
	}
	if !forced && !e.PrintedOnly {
		if _, err := e.applyMath(g, lines); err != nil {
			return nil, err
		}
	}

	var els []Element
	if strip {
		res.Elements = []map[string]any{}
		if len(lines) > 0 {
			l := lines[0]
			ink := "printed"
			if l.HW {
				ink = "handwritten"
			}
			res.Elements = append(res.Elements, map[string]any{
				"id": "e0", "type": "paragraph", "bbox": []any{0, 0, 1000, 1000}, "text": l.Text, "ink": ink,
				"lines": []any{map[string]any{"bbox": []any{0, 0, 1000, 1000},
					"quad": []any{[]any{0, 0}, []any{1000, 0}, []any{1000, 1000}, []any{0, 1000}}, "text": l.Text}},
			})
			lines = lines[:1]
			els = []Element{{ID: "e0", Type: "paragraph", Ink: ink, Text: l.Text, BBox: l.BBox, Lines: []int{0}}}
		}
	} else {
		opts := assembleOpts{lineOrder: hw.page}
		if opts.cont, err = e.mathContinuation(g); err != nil {
			return nil, err
		}
		if els, lines, err = e.rel.assemble(g, lines, regs, opts); err != nil {
			return nil, err
		}
		res.Elements = elementsJSON(els, lines, g.W, g.H)
		unrotate(res.Elements, rotK)
	}
	res.Rotation = 90 * rotK
	res.Markdown = Markdown(res.Elements, false)
	res.Page = pageOf(els, lines, rotK, g.W, g.H, inW, inH)
	return res, nil
}

// unrotatePx maps a point on the upright page (w x h, turned k quarter
// turns counter-clockwise from the input) back to the input's pixels.
func unrotatePx(p ocr.Point, k int, w, h float64) ocr.Point {
	switch k {
	case 1:
		return ocr.Point{X: h - p.Y, Y: p.X}
	case 2:
		return ocr.Point{X: w - p.X, Y: h - p.Y}
	case 3:
		return ocr.Point{X: p.Y, Y: w - p.X}
	}
	return p
}

func unrotateRect(b ocr.Rect, k int, w, h float64) ocr.Rect {
	a := unrotatePx(ocr.Point{X: b.X0, Y: b.Y0}, k, w, h)
	c := unrotatePx(ocr.Point{X: b.X1, Y: b.Y1}, k, w, h)
	return ocr.Rect{X0: math.Min(a.X, c.X), Y0: math.Min(a.Y, c.Y), X1: math.Max(a.X, c.X), Y1: math.Max(a.Y, c.Y)}
}

// pageOf maps the elements to an ocrkit page, in the input's pixels.
func pageOf(els []Element, lines []pageLine, k, w, h, inW, inH int) doc.Page {
	fw, fh := float64(w), float64(h)
	p := doc.Page{Number: 1, Width: inW, Height: inH, Blocks: []doc.Block{}, Lines: make([]ocr.Line, len(lines))}
	for i, l := range lines {
		var q ocr.Quad
		for j, pt := range l.Quad {
			q[j] = unrotatePx(pt, k, fw, fh)
		}
		p.Lines[i] = ocr.Line{Text: l.Text, Confidence: float32(l.Conf), Box: q, BBox: unrotateRect(l.BBox, k, fw, fh), DetScore: 1}
	}
	for _, e := range els {
		if e.Lines == nil {
			continue // a non-text region: in Elements, but no block of text
		}
		b := doc.Block{Kind: e.Type, Type: doc.Paragraph, Text: e.Text, BBox: unrotateRect(e.BBox, k, fw, fh),
			Lines: append([]int{}, e.Lines...)}
		sort.Ints(b.Lines)
		switch e.Type {
		case "title":
			b.Type, b.Level = doc.Heading, 1
		case "heading":
			b.Type, b.Level = doc.Heading, 2
		case "table":
			b.Type, b.Text, b.HeaderRows = doc.Table, "", e.Table.HeaderRows
			for _, c := range e.Table.Cells {
				cell := doc.Cell{Row: c.Row, Col: c.Col, RowSpan: c.RowSpan, ColSpan: c.ColSpan,
					Text: strings.ReplaceAll(c.Text, "\n", " "), Header: c.Header, Lines: append([]int{}, c.Lines...)}
				if !c.Empty {
					cell.BBox = unrotateRect(c.BBox, k, fw, fh)
				}
				b.Cells = append(b.Cells, cell)
			}
			b.Rows = doc.FoldRows(b.Cells, b.HeaderRows)
		}
		p.Blocks = append(p.Blocks, b)
	}
	return p
}
