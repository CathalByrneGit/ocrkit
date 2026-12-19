package doc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// borderedDoc is an invoice with a ruled table whose headers are centred in
// their cells while the values are left-aligned, so a header and its values
// don't overlap horizontally. The table starts one line-gap under the
// "Bill to" panel. Coordinates are from a real OCR run.
func borderedDoc() *Document {
	res := &ocr.Result{Width: 900, Height: 1100, Lines: []ocr.Line{
		line("INVOICE", 46, 54, 197, 84),
		line("Invoice Number: INV-2026-0042", 46, 113, 307, 136),
		line("Date: 12/03/2026", 47, 136, 188, 155),
		line("Bill to:", 44, 193, 108, 219),
		line("Acme Widgets Ltd", 45, 215, 197, 237),
		line("12 Harbour Road, Dublin", 46, 238, 249, 257),
		line("accounts@acme.example", 46, 260, 256, 279),
		line("SKU", 111, 304, 151, 326), line("Description", 319, 305, 411, 326), line("Qty", 560, 303, 596, 331), line("Amount", 712, 305, 779, 326),
		line("A-100", 51, 340, 103, 360), line("Steel bracket", 219, 339, 318, 361), line("4", 520, 339, 539, 364), line("€120.00", 643, 340, 707, 360),
		line("B-220", 53, 376, 103, 396), line("Hinge set", 217, 374, 294, 398), line("2", 521, 375, 538, 398), line("€45.50", 643, 375, 698, 396),
		line("Subtotal: €165.50", 47, 423, 190, 441),
		line("VAT: €38.07", 45, 443, 145, 464),
		line("Total Due: €203.57", 46, 464, 205, 483),
	}}
	return Analyze([]*ocr.Result{res})
}

func TestBorderedTableColumns(t *testing.T) {
	tables := borderedDoc().Tables()
	if len(tables) != 1 {
		t.Fatalf("want 1 table, got %d", len(tables))
	}
	want := [][]string{{"SKU", "Description", "Qty", "Amount"}, {"A-100", "Steel bracket", "4", "€120.00"}, {"B-220", "Hinge set", "2", "€45.50"}}
	got, _ := json.Marshal(tables[0])
	if w, _ := json.Marshal(want); string(got) != string(w) {
		t.Errorf("table:\n got %s\nwant %s", got, w)
	}
}

func TestSectionStopsAtTable(t *testing.T) {
	s, err := ParseSchema([]byte(`{"bill_to": {"name": "string", "address": "string", "email": "email"},
		"line_items": {"type": "array", "items": {"sku": "string", "qty": "integer", "amount": "money"}}}`))
	if err != nil {
		t.Fatal(err)
	}
	ex := Extract(borderedDoc(), s, DefaultExtractOptions())
	b, _ := json.MarshalIndent(ex.Fields, "", " ")
	bill, _ := ex.Fields["bill_to"].(map[string]any)
	if bill["name"] != "Acme Widgets Ltd" || bill["address"] != "12 Harbour Road, Dublin" || bill["email"] != "accounts@acme.example" {
		t.Errorf("bill_to: %s", b)
	}
	rows, _ := ex.Fields["line_items"].([]map[string]any)
	if len(rows) != 2 || rows[0]["sku"] != "A-100" || rows[1]["amount"] != 45.5 {
		t.Errorf("line_items: %s", b)
	}
}

// A table that matches but yields no values is not found.
func TestEmptyTableIsMissing(t *testing.T) {
	s, _ := ParseSchema([]byte(`{"parts": {"type": "array", "items": {"qty": "integer", "weight": "money"}}}`))
	d := Analyze([]*ocr.Result{{Width: 900, Height: 400, Lines: []ocr.Line{
		line("Qty", 40, 100, 100, 126), line("Weight", 300, 100, 380, 126),
		line("—", 40, 140, 60, 166), line("n/a", 300, 140, 340, 166),
		line("—", 40, 180, 60, 206), line("n/a", 300, 180, 340, 206),
	}}})
	ex := Extract(d, s, DefaultExtractOptions())
	rows, _ := ex.Fields["parts"].([]map[string]any)
	if m := ex.Sources["parts"]; m.Method != "missing" && len(rows) == 0 {
		t.Errorf("parts: null value with method %q, confidence %.2f", m.Method, m.Confidence)
	}
}

func TestSuggestKeepsTotalsOutOfSections(t *testing.T) {
	d := borderedDoc()
	ex := Extract(d, nil, DefaultExtractOptions())
	js := string(SchemaJSON(SuggestSchema(d, ex, true)))
	var m struct {
		Fields map[string]struct {
			Properties map[string]any `json:"properties"`
		} `json:"fields"`
	}
	if err := json.Unmarshal([]byte(js), &m); err != nil {
		t.Fatal(err)
	}
	bill := m.Fields["bill_to"].Properties
	if bill == nil {
		t.Fatalf("no bill_to group:\n%s", js)
	}
	for k := range bill {
		if strings.Contains(k, "subtotal") || strings.Contains(k, "vat") {
			t.Errorf("bill_to holds %s:\n%s", k, js)
		}
	}
}

func TestSchemaPaths(t *testing.T) {
	s, err := ParseSchema([]byte(`{"invoice_number": "string", "bill_to": {"name": "string", "email": "email"},
		"lines": {"type": "array", "items": {"sku": "string"}}, "total": "money"}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := strings.Join(s.Paths(), " "); got != "invoice_number bill_to.name bill_to.email lines total" {
		t.Errorf("paths: %s", got)
	}
}

// Panels closer together than a third of the page: "Ship To" starts inside
// the span "Bill To" would otherwise claim. Coordinates from a real run.
func TestSectionStopsAtNeighbourPanel(t *testing.T) {
	d := Analyze([]*ocr.Result{{Width: 900, Height: 1000, Lines: []ocr.Line{
		line("Bill To:", 46, 176, 107, 197), line("Ship To:", 337, 177, 410, 198),
		line("Acme Ltd", 44, 195, 123, 217), line("Beta Warehousing", 337, 196, 481, 218),
		line("1 Main Street", 45, 217, 152, 236), line("9 Dock Road", 337, 219, 440, 235),
		line("Dublin D02 X285", 47, 238, 177, 255), line("Cork T12 AB34", 338, 237, 456, 256),
		line("billing@acme.example", 46, 257, 220, 277), line("Phone: +353 21 555 0101", 338, 256, 536, 277),
	}}})
	s, _ := ParseSchema([]byte(`{"bill_to": {"name": "string", "address": "string", "email": "email", "phone": "phone"},
		"ship_to": {"name": "string", "address": "string", "phone": "phone"}}`))
	ex := Extract(d, s, DefaultExtractOptions())
	b, _ := json.MarshalIndent(ex.Fields, "", " ")
	bill, _ := ex.Fields["bill_to"].(map[string]any)
	ship, _ := ex.Fields["ship_to"].(map[string]any)
	if bill["address"] != "1 Main Street, Dublin D02 X285" || bill["phone"] != nil {
		t.Errorf("bill_to: %s", b)
	}
	if ship["name"] != "Beta Warehousing" || ship["address"] != "9 Dock Road, Cork T12 AB34" || ship["phone"] != "+353 21 555 0101" {
		t.Errorf("ship_to: %s", b)
	}
}
