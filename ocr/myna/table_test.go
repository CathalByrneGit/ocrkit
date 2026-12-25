package myna

import (
	"os"
	"slices"
	"testing"
)

type refTables struct {
	Page          string
	Width, Height int
	Segs          []struct {
		Text     string
		Box      [4]float32
		Size     float64
		Line     int
		Words    refWords
		Spaced   refWords
		Alt      *string
		AltWords refWords
	}
	Blocks []struct {
		Label string
		Segs  []int
		HTML  string
	}
}

func TestTablesMatchMyna(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to run")
	}
	model, err := openLayout(dir)
	if err != nil {
		t.Fatal(err)
	}
	var ref []refTables
	load(t, "testdata/table_pages.json", &ref)
	for _, p := range ref {
		path := p.Page
		if path[0] != '/' {
			path = "../../" + path
		}
		var segs []segment
		for _, s := range p.Segs {
			g := segment{text: s.Text, box: s.Box, size: s.Size, line: s.Line, words: s.Words.words(), spaced: s.Spaced.words()}
			if s.Alt != nil {
				g.alt, g.altW = *s.Alt, s.AltWords.words()
			}
			segs = append(segs, g)
		}
		// the reference has the label clean-ups off
		got, err := model.tableBlocks(readGray(t, path), segs, false)
		if err != nil {
			t.Fatal(err)
		}
		same := 0
		for _, want := range p.Blocks {
			if slices.ContainsFunc(got, func(b block) bool {
				return b.label == want.Label && slices.Equal(b.segs, want.Segs) && b.html == want.HTML
			}) {
				same++
				continue
			}
			at := slices.IndexFunc(got, func(b block) bool {
				return slices.ContainsFunc(b.segs, func(i int) bool { return slices.Contains(want.Segs, i) })
			})
			if at >= 0 {
				t.Logf("%s: want %s %v\n%s\ngot %s %v\n%s", p.Page, want.Label, want.Segs, want.HTML, got[at].label, got[at].segs, got[at].html)
			}
		}
		if same != len(p.Blocks) || len(got) != len(p.Blocks) {
			t.Errorf("%s: %d of %d blocks the same (%d found)", p.Page, same, len(p.Blocks), len(got))
		}
	}
}

type refWhole struct {
	Page          string
	Width, Height int
	Segs          []struct {
		Text     string
		Box      [4]float32
		Size     float64
		Line     int
		Conf     float64
		Words    refWords
		Spaced   refWords
		Alt      *string
		AltWords refWords
	}
	Blocks []struct{ Label, Text string }
	HTML   string
}

func TestPagesMatchMyna(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to run")
	}
	model, err := openLayout(dir)
	if err != nil {
		t.Fatal(err)
	}
	var ref []refWhole
	load(t, "testdata/whole_pages.json", &ref)
	for _, p := range ref {
		path := p.Page
		if path[0] != '/' {
			path = "../../" + path
		}
		var segs []segment
		for _, s := range p.Segs {
			g := segment{text: s.Text, box: s.Box, size: s.Size, line: s.Line, conf: s.Conf, words: s.Words.words(), spaced: s.Spaced.words()}
			if s.Alt != nil {
				g.alt, g.altW = *s.Alt, s.AltWords.words()
			}
			segs = append(segs, g)
		}
		got, err := model.page(readGray(t, path), segs, nil)
		if err != nil {
			t.Fatal(err)
		}
		for i := range max(len(got.blocks), len(p.Blocks)) {
			var want, have [2]string
			if i < len(p.Blocks) {
				want = [2]string{p.Blocks[i].Label, p.Blocks[i].Text}
			}
			if i < len(got.blocks) {
				have = [2]string{got.blocks[i].label, got.text(got.blocks[i])}
			}
			if want != have {
				t.Errorf("%s: block %d is %q, want %q", p.Page, i, have, want)
				break
			}
		}
		if h := got.html(); h != p.HTML {
			t.Errorf("%s: HTML differs:\n%s\nwant:\n%s", p.Page, h, p.HTML)
		}
	}
}

func TestCellLines(t *testing.T) {
	got := cellLines([]string{"Kil-", "rush", "Stroh-", "Heu", "non-", "A-", "4-", "tons", "a-", "bout"})
	want := []string{"Kilrush", "Stroh-", "Heu", "non-", "A-", "4-", "tons", "a-bout"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q, want %q", got, want)
	}
}

// The expected values are myna-ocr's _list_table, _one_line_rows,
// _demote_bullet_tables and _merge_tables on the same inputs.
func TestTableRules(t *testing.T) {
	list := "<table>\n<tr><td>•</td><td>Repair of the sea wall before winter</td></tr>\n<tr><td>2.</td><td>Purchase of a new crane</td></tr>\n</table>"
	data := "<table>\n<tr><td>Aurora</td><td>2</td></tr>\n<tr><td colspan=\"3\">all boats</td></tr>\n</table>"
	bare := "<table>\n<tr><td>o</td><td>Repair of the sea wall before winter</td></tr>\n<tr><td>-</td><td>Purchase of a new crane for the pier</td></tr>\n</table>"
	if !listLike(list) || listLike(data) {
		t.Error("listLike")
	}
	if !bulletList(bare) || bulletList(data) {
		t.Error("bulletList")
	}
	if n := tableColumns(data); n != 3 {
		t.Errorf("columns: %d", n)
	}
	at := func(x, y float32) segment { return segment{box: [4]float32{x, y, x + 100, y + 20}} }
	stacked := []segment{at(0, 0), at(0, 30), at(0, 60)}
	beside := []segment{at(0, 0), at(200, 2), at(0, 60)}
	if !oneLineRows(stacked, []int{0, 1, 2}) || oneLineRows(beside, []int{0, 1, 2}) || oneLineRows(stacked, []int{0}) {
		t.Error("oneLineRows")
	}
	segs := []segment{at(0, 0), at(0, 30), at(0, 60), at(0, 90), at(0, 120)}
	got := addTables(
		[]block{{label: "text", segs: []int{0, 1}}, {label: "heading", segs: []int{2}}, {label: "text", segs: []int{3, 4}}},
		[]block{{label: "table", segs: []int{1, 2, 3}}, {label: "text", segs: []int{4}}}, segs)
	want := []block{{label: "table", segs: []int{1, 2, 3}}, {label: "text", segs: []int{0}}, {label: "text", segs: []int{4}}}
	if !slices.EqualFunc(got, want, func(a, b block) bool { return a.label == b.label && slices.Equal(a.segs, b.segs) }) {
		t.Errorf("addTables: %v", got)
	}
}
