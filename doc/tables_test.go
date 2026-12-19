package doc

import (
	"reflect"
	"sort"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func TestFoldRowsSpanningHeader(t *testing.T) {
	cells := []Cell{
		{Row: 0, Col: 0, RowSpan: 2, ColSpan: 1, Text: "Item", Header: true},
		{Row: 0, Col: 1, RowSpan: 1, ColSpan: 2, Text: "Q1", Header: true},
		{Row: 1, Col: 1, RowSpan: 1, ColSpan: 1, Text: "Units", Header: true},
		{Row: 1, Col: 2, RowSpan: 1, ColSpan: 1, Text: "Value", Header: true},
		{Row: 2, Col: 0, RowSpan: 1, ColSpan: 1, Text: "a"},
		{Row: 2, Col: 1, RowSpan: 1, ColSpan: 1, Text: "1"},
		{Row: 2, Col: 2, RowSpan: 1, ColSpan: 1, Text: "2"},
	}
	want := [][]string{{"Item", "Q1 Units", "Q1 Value"}, {"a", "1", "2"}}
	if got := FoldRows(cells, 2); !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestFoldRowsColSpanBody(t *testing.T) {
	cells := []Cell{
		{Row: 0, Col: 0, RowSpan: 1, ColSpan: 1, Text: "A"},
		{Row: 0, Col: 1, RowSpan: 1, ColSpan: 1, Text: "B"},
		{Row: 0, Col: 2, RowSpan: 1, ColSpan: 1, Text: "C"},
		{Row: 1, Col: 0, RowSpan: 1, ColSpan: 3, Text: "Subtotal"},
	}
	want := [][]string{{"A", "B", "C"}, {"Subtotal", "Subtotal", "Subtotal"}}
	if got := FoldRows(cells, 1); !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestFoldRowsNoHeader(t *testing.T) {
	cells := []Cell{
		{Row: 0, Col: 0, RowSpan: 1, ColSpan: 1, Text: "x"},
		{Row: 1, Col: 0, RowSpan: 1, ColSpan: 1, Text: "y"},
	}
	if got := FoldRows(cells, 0); !reflect.DeepEqual(got, [][]string{{"x"}, {"y"}}) {
		t.Fatalf("got %q", got)
	}
}

func mergePage() Page {
	lines := make([]ocr.Line, 8)
	for i := range lines {
		y := float64(i * 20)
		lines[i] = ocr.Line{Text: string(rune('a' + i)), BBox: ocr.Rect{X0: 0, Y0: y, X1: 50, Y1: y + 10}}
	}
	r := func(a, b int) ocr.Rect { return ocr.Rect{X0: 0, Y0: float64(a * 20), X1: 50, Y1: float64(b*20 + 10)} }
	return Page{Lines: lines, Blocks: []Block{
		{Type: Heading, Level: 1, Text: "a", BBox: r(0, 0), Lines: []int{0}},
		{Type: Table, Rows: [][]string{{"b", "c"}, {"d", "e"}}, BBox: r(1, 4), Lines: []int{1, 2, 3, 4}},
		{Type: Paragraph, Text: "f g", BBox: r(5, 6), Lines: []int{5, 6}},
		{Type: Paragraph, Text: "h", BBox: r(7, 7), Lines: []int{7}},
	}}
}

func TestMergeTablesNoTables(t *testing.T) {
	p := mergePage()
	before := mergePage()
	MergeTables(&p, nil)
	if !reflect.DeepEqual(p, before) {
		t.Fatalf("page changed: %+v", p.Blocks)
	}
}

func TestMergeTablesReplacesBlocks(t *testing.T) {
	p := mergePage()
	tb := Block{Type: Table, Rows: [][]string{{"x"}}, Lines: []int{1, 2, 3, 4, 5, 6}}
	MergeTables(&p, []Block{tb})
	var types []string
	for _, b := range p.Blocks {
		types = append(types, b.Type)
	}
	if !reflect.DeepEqual(types, []string{Heading, Table, Paragraph}) {
		t.Fatalf("blocks %v", types)
	}
	if !reflect.DeepEqual(p.Blocks[1].Lines, tb.Lines) || !reflect.DeepEqual(p.Blocks[2].Lines, []int{7}) {
		t.Fatalf("blocks %+v", p.Blocks)
	}
}

func TestMergeTablesEveryLineOnce(t *testing.T) {
	p := mergePage()
	p.Blocks[2] = Block{Type: Paragraph, Text: "f g", Lines: []int{5, 6}}
	// the table takes line 6 out of a paragraph and lines 2-3 out of the built-in table
	MergeTables(&p, []Block{{Type: Table, Rows: [][]string{{"x"}}, Lines: []int{2, 3, 6}}})
	var all []int
	for _, b := range p.Blocks {
		all = append(all, b.Lines...)
	}
	sort.Ints(all)
	if !reflect.DeepEqual(all, []int{0, 1, 2, 3, 4, 5, 6, 7}) {
		t.Fatalf("lines %v in blocks %+v", all, p.Blocks)
	}
	// the built-in table's leftovers (1, 4) become a paragraph after the new table
	if b := p.Blocks[1]; b.Type != Table || !reflect.DeepEqual(b.Lines, []int{2, 3, 6}) {
		t.Fatalf("block 1: %+v", b)
	}
	if b := p.Blocks[2]; b.Type != Paragraph || b.Text != "b e" || !reflect.DeepEqual(b.Lines, []int{1, 4}) {
		t.Fatalf("block 2: %+v", b)
	}
	if b := p.Blocks[3]; b.Text != "f" || !reflect.DeepEqual(b.Lines, []int{5}) || b.BBox != p.Lines[5].BBox {
		t.Fatalf("block 3: %+v", b)
	}
}

func TestMergeTablesKeepsBetterBuiltinTable(t *testing.T) {
	p := mergePage()
	// same lines as the built-in table (1-4), but a sparser grid
	sparse := Block{Type: Table, Lines: []int{1, 2, 3, 4}, Cells: []Cell{
		{Row: 0, Col: 1, RowSpan: 1, ColSpan: 1, Text: "b", Lines: []int{1}},
		{Row: 0, Col: 0, RowSpan: 1, ColSpan: 1}, {Row: 0, Col: 2, RowSpan: 1, ColSpan: 1},
		{Row: 1, Col: 0, RowSpan: 1, ColSpan: 1, Text: "d", Lines: []int{3}},
		{Row: 1, Col: 1, RowSpan: 1, ColSpan: 1, Text: "c e", Lines: []int{2, 4}}, {Row: 1, Col: 2, RowSpan: 1, ColSpan: 1},
	}}
	before := mergePage()
	MergeTables(&p, []Block{sparse})
	if !reflect.DeepEqual(p, before) {
		t.Fatalf("built-in table replaced: %+v", p.Blocks[1])
	}
	// a grid as full as the built-in one replaces it
	full := Block{Type: Table, Lines: []int{1, 2, 3, 4}, Cells: []Cell{
		{Row: 0, Col: 0, RowSpan: 1, ColSpan: 1, Text: "b", Lines: []int{1}}, {Row: 0, Col: 1, RowSpan: 1, ColSpan: 1, Text: "c", Lines: []int{2}},
		{Row: 1, Col: 0, RowSpan: 1, ColSpan: 1, Text: "d", Lines: []int{3}}, {Row: 1, Col: 1, RowSpan: 1, ColSpan: 1, Text: "e", Lines: []int{4}},
	}}
	MergeTables(&p, []Block{full})
	if len(p.Blocks[1].Cells) != 4 {
		t.Fatalf("full table not merged: %+v", p.Blocks[1])
	}
}
