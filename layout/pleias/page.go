package pleias

import (
	"image"
	"sort"
	"strings"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Tables finds a page's tables with rel2 and returns them as table blocks
// whose cells point at the page's lines. Tables smaller than 2 x 2 are
// left to the built-in layout.
func (m *Model) Tables(img image.Image, lines []ocr.Line) ([]doc.Block, error) {
	ls := prepare(lines)
	if len(ls) == 0 {
		return nil, nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	g := Gray(img)
	hr, vr, w, h := ruleMaps(g)
	f, bags := featuresWith(g, ls, hr, vr, w, h)
	o, err := m.run(f, glyphEmb(m.gemb, m.dim, bags), nil)
	if err != nil {
		return nil, err
	}
	var out []doc.Block
	for _, t := range decode(ls, o) {
		gr := build(ls, t, hr, w, h)
		if gr == nil || gr.NRows < 2 || gr.NCols < 2 {
			continue
		}
		blk := doc.Block{Type: doc.Table, HeaderRows: gr.HeaderRows}
		first := true
		for _, c := range gr.Cells {
			cell := doc.Cell{Row: c.Row, Col: c.Col, RowSpan: c.RowSpan, ColSpan: c.ColSpan,
				Text: strings.ReplaceAll(c.Text, "\n", " "), Header: c.Header, Lines: []int{}}
			if !c.Empty {
				cell.BBox = c.BBox
				for _, i := range c.Lines {
					cell.Lines = append(cell.Lines, ls[i].Src)
				}
				sort.Ints(cell.Lines)
				blk.Lines = append(blk.Lines, cell.Lines...)
				if first {
					blk.BBox, first = c.BBox, false
				} else {
					blk.BBox = blk.BBox.Union(c.BBox)
				}
			}
			blk.Cells = append(blk.Cells, cell)
		}
		sort.Ints(blk.Lines)
		blk.Rows = doc.FoldRows(blk.Cells, blk.HeaderRows)
		out = append(out, blk)
	}
	return out, nil
}
