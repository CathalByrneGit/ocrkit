package myna

import (
	"html"
	"image"
	"image/draw"
	"regexp"
	"strconv"
	"strings"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/layout/pleias"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// DPI is the resolution PDF pages are rendered at for these models.
const DPI = 200

// Read reads one page image into ocrkit's document form.
func (e *Engine) Read(img image.Image) (doc.Page, error) {
	g := gray(img)
	p, err := e.read(g)
	if err != nil {
		return doc.Page{}, err
	}
	return p.document(), nil
}

// gray is the page in grey, transparency showing white.
func gray(img image.Image) *image.Gray {
	if o, ok := img.(interface{ Opaque() bool }); ok && !o.Opaque() {
		flat := image.NewRGBA(image.Rect(0, 0, img.Bounds().Dx(), img.Bounds().Dy()))
		draw.Draw(flat, flat.Rect, image.White, image.Point{}, draw.Src)
		draw.Draw(flat, flat.Rect, img, img.Bounds().Min, draw.Over)
		img = flat
	}
	g := pleias.Gray(img)
	if g.Stride != g.Rect.Dx() || g.Rect.Min != (image.Point{}) {
		b, w, h := pixels(g)
		g = &image.Gray{Pix: b, Stride: w, Rect: image.Rect(0, 0, w, h)}
	}
	return g
}

func rect(b [4]float32) ocr.Rect {
	return ocr.Rect{X0: float64(b[0]), Y0: float64(b[1]), X1: float64(b[2]), Y1: float64(b[3])}
}

var (
	gridRow  = regexp.MustCompile(`(?s)<tr>(.*?)</tr>`)
	gridCell = regexp.MustCompile(`(?s)<t([hd])([^>]*)>(.*?)</t[hd]>`)
	rowSpans = regexp.MustCompile(`rowspan="(\d+)"`)
	colSpans = regexp.MustCompile(`colspan="(\d+)"`)
)

// gridOf reads a table's HTML back into its flat grid, its cells and the
// number of head rows.
func gridOf(table string) (rows [][]string, cells []doc.Cell, heads int) {
	span := func(re *regexp.Regexp, attrs string) int {
		if m := re.FindStringSubmatch(attrs); m != nil {
			n, _ := strconv.Atoi(m[1])
			return max(n, 1)
		}
		return 1
	}
	taken := map[[2]int]bool{}
	cols := 0
	found := gridRow.FindAllStringSubmatch(table, -1)
	for r, m := range found {
		col, head := 0, false
		for _, c := range gridCell.FindAllStringSubmatch(m[1], -1) {
			for taken[[2]int{r, col}] {
				col++
			}
			x := doc.Cell{Row: r, Col: col, RowSpan: span(rowSpans, c[2]), ColSpan: span(colSpans, c[2]),
				Text: html.UnescapeString(strings.ReplaceAll(c[3], "<br>", " ")), Lines: []int{}, Header: c[1] == "h"}
			head = head || x.Header
			for i := range x.RowSpan {
				for k := range x.ColSpan {
					taken[[2]int{r + i, col + k}] = true
				}
			}
			col += x.ColSpan
			cols = max(cols, col)
			cells = append(cells, x)
		}
		if head && heads == r {
			heads++
		}
	}
	rows = make([][]string, len(found))
	for r := range rows {
		rows[r] = make([]string, cols)
	}
	for _, c := range cells {
		if c.Row < len(rows) && c.Col < cols {
			rows[c.Row][c.Col] = c.Text
		}
	}
	return rows, cells, heads
}

// written is a block's text as myna-ocr cleans it on the way out.
func written(s string) string { return joinCJK(dropJunkHan(ligatures.Replace(s))) }

// document is the page as ocrkit's blocks and lines.
func (p *page) document() doc.Page {
	out := doc.Page{Number: 1, Width: p.width, Height: p.height, Blocks: []doc.Block{}}
	for _, s := range p.segs {
		r := rect(s.box)
		q := ocr.Quad{{X: r.X0, Y: r.Y0}, {X: r.X1, Y: r.Y0}, {X: r.X1, Y: r.Y1}, {X: r.X0, Y: r.Y1}}
		out.Lines = append(out.Lines, ocr.Line{Text: written(s.text), Confidence: float32(s.conf), Box: q, BBox: r, DetScore: 1})
	}
	over, levels := p.acrossBlocks(), p.headingLevels()
	list := false // the last block is a list still open
	for k, b := range p.blocks {
		lines := append([]int{}, b.segs...)
		if b.label == "list" {
			t := written(p.blockText(b.segs))
			if !ownMarker.MatchString(t) {
				if !list {
					out.Blocks = append(out.Blocks, doc.Block{Type: doc.List, BBox: rect(b.box), Lines: []int{}})
					list = true
				}
				l := &out.Blocks[len(out.Blocks)-1]
				l.Items = append(l.Items, t)
				l.Lines = append(l.Lines, lines...)
				l.BBox = rect(unionOf([][4]float32{{float32(l.BBox.X0), float32(l.BBox.Y0), float32(l.BBox.X1), float32(l.BBox.Y1)}, b.box}))
				continue
			}
			list = false
			out.Blocks = append(out.Blocks, doc.Block{Type: doc.Paragraph, Kind: "list", Text: t, BBox: rect(b.box), Lines: lines})
			continue
		}
		list = false
		if b.label == "table" && b.html != "" {
			rows, cells, heads := gridOf(written(b.html))
			out.Blocks = append(out.Blocks, doc.Block{Type: doc.Table, Rows: rows, Cells: cells, HeaderRows: heads, BBox: rect(b.box), Lines: lines})
			continue
		}
		t, ok := over[k]
		if !ok {
			t = p.blockText(b.segs)
		}
		if t = written(t); t == "" {
			continue
		}
		x := doc.Block{Type: doc.Paragraph, Text: t, BBox: rect(b.box), Lines: lines}
		switch b.label {
		case "heading":
			x.Type, x.Level = doc.Heading, levels[k]
			if x.Level == 0 {
				x.Level = 2
			}
		case "text":
		default:
			x.Kind = b.label
		}
		out.Blocks = append(out.Blocks, x)
	}
	return out
}
