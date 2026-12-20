package pleias

import (
	"strings"
	"sync"
	"testing"

	"github.com/CathalByrneGit/ocrkit/doc"
)

func TestTablesReference(t *testing.T) {
	m := loadModel(t)
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		blocks, err := m.Tables(fx.img, fx.ocrLines())
		if err != nil {
			t.Fatal(err)
		}
		want := 0
		for _, ft := range fx.Tables {
			if ft.Result.NRows >= 2 && ft.Result.NCols >= 2 {
				want++
			}
		}
		if len(blocks) != want {
			t.Fatalf("%s: %d tables, want %d", name, len(blocks), want)
		}
		for k, b := range blocks {
			ft := fx.Tables[k]
			if b.Type != doc.Table || b.HeaderRows != ft.Result.HeaderRows || len(b.Cells) != len(ft.Result.Cells) {
				t.Fatalf("%s table %d: %+v", name, k, b)
			}
			for i, c := range b.Cells {
				w := ft.Result.Cells[i]
				if len(c.Lines) != len(w.Lines) {
					t.Fatalf("%s table %d cell %d: lines %v, want %v", name, k, i, c.Lines, w.Lines)
				}
				for j, l := range w.Lines {
					if c.Lines[j] != fx.Order[l] {
						t.Errorf("%s table %d cell %d: line %d, want ocrkit line %d", name, k, i, c.Lines[j], fx.Order[l])
					}
				}
				if strings.Contains(c.Text, "\n") {
					t.Errorf("%s: cell text %q keeps a newline", name, c.Text)
				}
			}
		}
		switch name {
		case "multiline":
			multi := false
			for _, c := range blocks[0].Cells {
				multi = multi || len(c.Lines) >= 2
			}
			if !multi {
				t.Errorf("multiline: no cell with several lines")
			}
		case "spanning":
			head := strings.Join(blocks[0].Rows[0], "|")
			if !strings.Contains(head, "Q1 Units") || !strings.Contains(head, "Q2 Value") {
				t.Errorf("spanning: header row %q", head)
			}
		}
	}
}

func TestTablesConcurrent(t *testing.T) {
	m := loadModel(t)
	fx := loadFixture(t, "two")
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := m.Tables(fx.img, fx.ocrLines()); err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
}

func TestTablesNoLines(t *testing.T) {
	var m Model // no model needed: nothing to run
	fx := loadFixture(t, "two")
	if b, err := m.Tables(fx.img, nil); err != nil || b != nil {
		t.Fatalf("got %v, %v", b, err)
	}
}
