package doc

import (
	"slices"
	"strings"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// FoldRows lays cells out as the flat grid every table consumer reads: a
// cell fills every slot it spans, and the first headerRows rows fold into
// one header row, each column's texts joined top to bottom ("Q1 Units").
func FoldRows(cells []Cell, headerRows int) [][]string {
	nr, nc := 0, 0
	for _, c := range cells {
		nr, nc = max(nr, c.Row+max(1, c.RowSpan)), max(nc, c.Col+max(1, c.ColSpan))
	}
	grid := make([][]string, nr)
	for r := range grid {
		grid[r] = make([]string, nc)
	}
	for _, c := range cells {
		for r := c.Row; r < c.Row+max(1, c.RowSpan); r++ {
			for k := c.Col; k < c.Col+max(1, c.ColSpan); k++ {
				grid[r][k] = c.Text
			}
		}
	}
	h := min(headerRows, nr)
	if h <= 1 {
		return grid
	}
	head := make([]string, nc)
	for k := range head {
		var parts []string
		for r := 0; r < h; r++ {
			if t := grid[r][k]; t != "" && (r == 0 || t != grid[r-1][k]) {
				parts = append(parts, t)
			}
		}
		head[k] = strings.Join(parts, " ")
	}
	return append([][]string{head}, grid[h:]...)
}

// MergeTables puts tables found by a structure model into a page laid out
// by Analyze. Each table takes the place of the first block holding any
// of its lines; blocks left with only some of their lines keep the rest
// as a paragraph, and blocks left with none go. A table holding exactly
// the lines of a built-in table replaces it only if its grid has no more
// empty slots.
func MergeTables(p *Page, tables []Block) {
	var keep []Block
	for _, tb := range tables {
		if !worseThanBuiltin(p, tb) {
			keep = append(keep, tb)
		}
	}
	tables = keep
	if len(tables) == 0 {
		return
	}
	taken := map[int]int{} // line -> table
	for t, tb := range tables {
		for _, l := range tb.Lines {
			taken[l] = t
		}
	}
	placed := make([]bool, len(tables))
	var out []Block
	for _, b := range p.Blocks {
		var rest []int
		for _, l := range b.Lines {
			t, ok := taken[l]
			if !ok {
				rest = append(rest, l)
				continue
			}
			if !placed[t] {
				placed[t] = true
				out = append(out, tables[t])
			}
		}
		switch {
		case len(rest) == len(b.Lines):
			out = append(out, b)
		case len(rest) > 0:
			out = append(out, leftover(p.Lines, rest))
		}
	}
	for t, tb := range tables { // lines no block held
		if !placed[t] {
			out = append(out, tb)
		}
	}
	p.Blocks = out
}

func leftover(lines []ocr.Line, idx []int) Block {
	b := Block{Type: Paragraph, Lines: slices.Clone(idx), BBox: lines[idx[0]].BBox}
	var parts []string
	for _, i := range idx {
		parts = append(parts, strings.TrimSpace(lines[i].Text))
		b.BBox = b.BBox.Union(lines[i].BBox)
	}
	b.Text = strings.Join(parts, " ")
	return b
}

func worseThanBuiltin(p *Page, tb Block) bool {
	for _, b := range p.Blocks {
		if b.Type != Table || !sameLines(b.Lines, tb.Lines) {
			continue
		}
		rows := tb.Rows
		if rows == nil {
			rows = FoldRows(tb.Cells, tb.HeaderRows)
		}
		return emptySlots(rows) > emptySlots(b.Rows)
	}
	return false
}

func sameLines(a, b []int) bool {
	return slices.Equal(slices.Sorted(slices.Values(a)), slices.Sorted(slices.Values(b)))
}

func emptySlots(rows [][]string) int {
	n := 0
	for _, r := range rows {
		for _, c := range r {
			if strings.TrimSpace(c) == "" {
				n++
			}
		}
	}
	return n
}
