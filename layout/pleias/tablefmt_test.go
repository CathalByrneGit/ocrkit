package pleias

import (
	"math"
	"reflect"
	"strconv"
	"testing"
)

// fixtureTableIn rebuilds a table's decode output from the fixture.
func fixtureTableIn(fx *fixture, ft fixtureTable) tableIn {
	t := tableIn{Idx: ft.Idx, RowG: map[int]int{}, ColG: map[int]int{}, CellG: map[int]int{},
		Head: map[int]bool{}, CSpan: map[int]int{}, RSpan: map[int]int{}}
	for _, i := range ft.Idx {
		k := strconv.Itoa(i)
		t.RowG[i], t.ColG[i], t.CellG[i] = ft.RowG[k], ft.ColG[k], fx.CellG[i]
		t.Head[i] = fx.Cls[i] == clsTableHeader
		t.CSpan[i], t.RSpan[i] = ft.CSpan[k], ft.RSpan[k]
	}
	return t
}

func TestBuildMatchesReference(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		hr, _, w, h := ruleMaps(Gray(fx.img))
		for k, ft := range fx.Tables {
			g := build(ls, fixtureTableIn(fx, ft), hr, w, h)
			r := ft.Result
			if g == nil {
				t.Fatalf("%s table %d: nil grid", name, k)
			}
			if g.NRows != r.NRows || g.NCols != r.NCols || g.HeaderRows != r.HeaderRows || g.OK != r.GridOK {
				t.Errorf("%s table %d: %dx%d header %d ok %v, want %dx%d header %d ok %v", name, k,
					g.NRows, g.NCols, g.HeaderRows, g.OK, r.NRows, r.NCols, r.HeaderRows, r.GridOK)
			}
			if len(g.Cells) != len(r.Cells) {
				t.Fatalf("%s table %d: %d cells, want %d", name, k, len(g.Cells), len(r.Cells))
			}
			for i, c := range g.Cells {
				w := r.Cells[i]
				lines := c.Lines
				if lines == nil {
					lines = []int{}
				}
				if c.Row != w.Row || c.Col != w.Col || c.RowSpan != w.RowSpan || c.ColSpan != w.ColSpan ||
					c.Text != w.Text || !reflect.DeepEqual(lines, w.Lines) || c.Header != w.IsHeader || c.Empty != w.Empty {
					t.Errorf("%s table %d cell %d: got %+v, want %+v", name, k, i, c, w)
					continue
				}
				if w.BBox != nil {
					got := [4]float64{c.BBox.X0, c.BBox.Y0, c.BBox.X1, c.BBox.Y1}
					for j := range got {
						if math.Abs(got[j]-w.BBox[j]) > 1e-6 {
							t.Errorf("%s table %d cell %d: bbox %v, want %v", name, k, i, got, *w.BBox)
							break
						}
					}
				}
			}
		}
	}
}

func TestBuildEmpty(t *testing.T) {
	if g := build(nil, tableIn{}, nil, 0, 0); g != nil {
		t.Fatalf("got %+v for an empty table", g)
	}
}
