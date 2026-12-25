package doc

import (
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func line(text string, x0, y0, x1, y1 float64) ocr.Line {
	r := ocr.Rect{X0: x0, Y0: y0, X1: x1, Y1: y1}
	return ocr.Line{Text: text, Confidence: 0.99, BBox: r,
		Box: ocr.Quad{{X: x0, Y: y0}, {X: x1, Y: y0}, {X: x1, Y: y1}, {X: x0, Y: y1}}}
}

func sampleDoc() *Document {
	res := &ocr.Result{Width: 900, Height: 700, Lines: []ocr.Line{
		line("INVOICE", 40, 30, 200, 75),
		line("Invoice No: INV-2024-0042", 40, 110, 390, 136),
		line("Date: 12/03/2024", 40, 154, 265, 180),
		line("Item", 40, 330, 100, 356), line("Qty", 260, 330, 310, 356), line("Price", 386, 330, 462, 356),
		line("Widget A", 40, 375, 155, 401), line("2", 289, 375, 309, 401), line("$10.00", 388, 375, 474, 401),
		line("Gadget B", 40, 419, 153, 445), line("1", 288, 419, 308, 445), line("$1,025.50", 389, 419, 495, 445),
		line("Call +353 1 234 5678 or visit www.example.com", 40, 520, 640, 546),
	}}
	return Analyze([]*ocr.Result{res})
}

func TestLayoutMarkdown(t *testing.T) {
	md := sampleDoc().Markdown()
	for _, want := range []string{"# INVOICE", "| Item | Qty | Price |", "| Gadget B | 1 | $1,025.50 |", "Date: 12/03/2024"} {
		if !strings.Contains(md, want) {
			t.Errorf("markdown missing %q:\n%s", want, md)
		}
	}
}

func TestExtract(t *testing.T) {
	s, err := ParseSchema([]byte(`{"invoice_number":"string","date":"date","total":"money",
		"items":{"type":"array","items":{"item":"string","qty":"integer","price":"money"}}}`))
	if err != nil {
		t.Fatal(err)
	}
	ex := Extract(sampleDoc(), s, DefaultExtractOptions())
	if ex.Fields["invoice_number"] != "INV-2024-0042" || ex.Fields["date"] != "2024-03-12" {
		t.Errorf("fields: %v", ex.Fields)
	}
	items := ex.Fields["items"].([]map[string]any)
	if len(items) != 2 || items[1]["price"] != 1025.5 || items[1]["qty"] != int64(1) {
		t.Errorf("items: %v", items)
	}
	types := map[string]int{}
	for _, e := range ex.Entities {
		types[e.Type]++
	}
	if types["phone"] != 1 || types["url"] != 1 || types["money"] != 2 || types["date"] != 1 {
		t.Errorf("entities: %v", types)
	}
	csv, err := CSV(sampleDoc(), ex, CSVTables, -1)
	if err != nil || !strings.Contains(string(csv), `Gadget B,1,"$1,025.50"`) {
		t.Errorf("csv: %s %v", csv, err)
	}
}

func TestParsers(t *testing.T) {
	for in, want := range map[string]float64{"$1,234.50": 1234.5, "1.234,50 €": 1234.5, "EUR 12": 12, "1,234": 1234, "12,5": 12.5} {
		if v, _, ok := ParseMoney(in); !ok || v != want {
			t.Errorf("ParseMoney(%q) = %v", in, v)
		}
	}
	for in, want := range map[string]string{"2024-03-12": "2024-03-12", "12/03/2024": "2024-03-12", "25/12/2024": "2024-12-25", "March 5, 2024": "2024-03-05", "5 Mar 2024": "2024-03-05"} {
		if v, ok := ParseDate(in, true); !ok || v != want {
			t.Errorf("ParseDate(%q) = %v", in, v)
		}
	}
}

// A heading that starts like a list item is not escaped: the "#" already
// decides what it is. A paragraph's number is escaped at its full stop, as
// Markdown allows no backslash before a digit.
func TestMarkdownNumberedText(t *testing.T) {
	d := &Document{Pages: []Page{{Blocks: []Block{
		{Type: Heading, Level: 2, Text: "1. The north quay"},
		{Type: Paragraph, Text: "1897. The year it was built."},
		{Type: Paragraph, Text: "# not a heading"},
	}}}}
	want := "## 1. The north quay\n\n1897\\. The year it was built.\n\n\\# not a heading\n"
	if got := d.Markdown(); got != want {
		t.Errorf("%q", got)
	}
}
