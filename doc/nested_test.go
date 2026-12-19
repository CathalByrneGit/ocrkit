package doc

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func nestedDoc() *Document {
	res := &ocr.Result{Width: 1000, Height: 900, Lines: []ocr.Line{
		line("INVOICE", 40, 30, 200, 75),
		line("Invoice No: INV-7", 40, 100, 300, 126),
		line("Bill To:", 40, 170, 140, 196), line("Ship To:", 560, 170, 670, 196),
		line("Acme Ltd", 40, 205, 160, 231), line("Beta Warehousing", 560, 205, 760, 231),
		line("1 Main Street", 40, 238, 200, 264), line("9 Dock Road", 560, 238, 700, 264),
		line("Dublin", 40, 271, 120, 297), line("Cork", 560, 271, 620, 297),
		line("billing@acme.ie", 40, 304, 230, 330), line("Phone: +353 21 555 0101", 560, 304, 860, 330),
		line("SKU", 40, 400, 100, 426), line("Description", 200, 400, 340, 426), line("Qty", 500, 400, 550, 426), line("Amount", 700, 400, 800, 426),
		line("A-1", 40, 445, 90, 471), line("Widget", 200, 445, 290, 471), line("2", 520, 445, 535, 471), line("$20.00", 700, 445, 780, 471),
		line("B-2", 40, 490, 90, 516), line("Gadget", 200, 490, 290, 516), line("5", 520, 490, 535, 516), line("$50.00", 700, 490, 780, 516),
		line("Total: $70.00", 600, 560, 800, 586),
	}}
	return Analyze([]*ocr.Result{res})
}

func TestNestedShorthand(t *testing.T) {
	s, err := ParseSchema([]byte(`{
		"invoice_number": "string",
		"bill_to": {"name": "string", "address": "string", "email": "email"},
		"ship_to": {"name": "string", "address": "string", "phone": "phone"},
		"lines": {"type": "array", "items": {"product": {"sku": "string", "description": "string"}, "qty": "integer", "amount": "money"}},
		"totals": {"total": "money"}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	ex := Extract(nestedDoc(), s, DefaultExtractOptions())
	b, _ := json.MarshalIndent(ex.Fields, "", " ")
	bill, _ := ex.Fields["bill_to"].(map[string]any)
	ship, _ := ex.Fields["ship_to"].(map[string]any)
	if bill["name"] != "Acme Ltd" || bill["email"] != "billing@acme.ie" || bill["address"] != "1 Main Street, Dublin" {
		t.Errorf("bill_to: %s", b)
	}
	if ship["name"] != "Beta Warehousing" || ship["address"] != "9 Dock Road, Cork" || ship["phone"] != "+353 21 555 0101" {
		t.Errorf("ship_to: %s", b)
	}
	rows, _ := ex.Fields["lines"].([]map[string]any)
	if len(rows) != 2 {
		t.Fatalf("lines: %s", b)
	}
	prod, _ := rows[1]["product"].(map[string]any)
	if prod["sku"] != "B-2" || prod["description"] != "Gadget" || rows[1]["qty"] != int64(5) || rows[1]["amount"] != 50.0 {
		t.Errorf("row: %v", rows[1])
	}
	if tot, _ := ex.Fields["totals"].(map[string]any); tot["total"] != 70.0 {
		t.Errorf("totals: %s", b)
	}
	if m := ex.Sources["bill_to.email"]; m.BBox == nil || m.Confidence < 0.8 {
		t.Errorf("bill_to.email source: %+v", m)
	}
	if m := ex.Sources["ship_to.name"]; m.Method != "section" || m.BBox == nil {
		t.Errorf("ship_to.name source: %+v", m)
	}
	csv, err := CSV(nestedDoc(), ex, CSVFields, -1)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"bill_to.name,Acme Ltd", "lines[1].product.sku,B-2"} {
		if !strings.Contains(string(csv), want) {
			t.Errorf("csv missing %q:\n%s", want, csv)
		}
	}
}

func TestJSONSchemaRefs(t *testing.T) {
	// as emitted by Pydantic's model_json_schema()
	s, err := ParseSchema([]byte(`{
		"$defs": {
			"Party": {"type": "object", "properties": {"name": {"type": "string"}, "email": {"anyOf": [{"type": "string", "format": "email"}, {"type": "null"}]}}},
			"Line": {"type": "object", "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}}
		},
		"type": "object",
		"properties": {
			"bill_to": {"$ref": "#/$defs/Party", "x-labels": ["invoice to"]},
			"lines": {"type": "array", "items": {"$ref": "#/$defs/Line"}},
			"tags": {"type": "array", "items": {"type": "string"}}
		}
	}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Fields) != 3 {
		t.Fatalf("fields: %d", len(s.Fields))
	}
	bill := s.Fields[0]
	if bill.Type != "object" || len(bill.Props) != 2 || bill.Props[1].Type != "email" || len(bill.Labels) != 1 {
		t.Errorf("bill_to: %+v", bill)
	}
	if l := s.Fields[1]; l.Elem == nil || len(l.Elem.Props) != 2 || l.Elem.Props[1].Type != "integer" {
		t.Errorf("lines: %+v", l.Elem)
	}
	if tg := s.Fields[2]; tg.Elem == nil || tg.Elem.Type != "string" {
		t.Errorf("tags: %+v", tg.Elem)
	}
	ex := Extract(nestedDoc(), s, DefaultExtractOptions())
	if b, _ := ex.Fields["bill_to"].(map[string]any); b["email"] != "billing@acme.ie" {
		t.Errorf("bill_to: %v", ex.Fields)
	}
	if m := ex.Sources["tags"]; m.Method != "missing" || !m.Review {
		t.Errorf("tags source: %+v", m)
	}
	if _, err := ParseSchema([]byte(`{"$defs":{"A":{"$ref":"#/$defs/A"}},"properties":{"a":{"$ref":"#/$defs/A"}}}`)); err == nil {
		t.Error("recursive $ref: want error")
	}
}

func TestListField(t *testing.T) {
	res := &ocr.Result{Width: 800, Height: 600, Lines: []ocr.Line{
		line("Skills", 40, 30, 140, 60),
		line("• Go", 60, 80, 120, 106),
		line("• Rust", 60, 115, 140, 141),
		line("• SQL", 60, 150, 130, 176),
	}}
	d := Analyze([]*ocr.Result{res})
	s, _ := ParseSchema([]byte(`{"skills": {"type": "list", "items": "string"}}`))
	ex := Extract(d, s, DefaultExtractOptions())
	got, _ := ex.Fields["skills"].([]any)
	if len(got) != 3 || got[1] != "Rust" {
		t.Errorf("skills: %#v\n%s", ex.Fields, d.Markdown())
	}
}

func TestSuggestNested(t *testing.T) {
	d := nestedDoc()
	ex := Extract(d, nil, DefaultExtractOptions())
	js := SchemaJSON(SuggestSchema(d, ex, true))
	for _, want := range []string{`"bill_to": {"type": "object"`, `"ship_to": {"type": "object"`, `"email": {"type": "email"}`, `"items": {"type": "object", "properties"`} {
		if !strings.Contains(string(js), want) {
			t.Errorf("suggestion missing %s:\n%s", want, js)
		}
	}
	s, err := ParseSchema(js)
	if err != nil {
		t.Fatalf("%v\n%s", err, js)
	}
	ex = Extract(d, s, DefaultExtractOptions())
	ship, _ := ex.Fields["ship_to"].(map[string]any)
	bill, _ := ex.Fields["bill_to"].(map[string]any)
	if ship["phone"] != "+353 21 555 0101" || ship["name"] != "Beta Warehousing" || bill["email"] != "billing@acme.ie" || bill["address"] != "1 Main Street, Dublin" {
		t.Errorf("round trip: %v\n%s", ex.Fields, js)
	}
	if _, ok := ex.Fields["phone"]; ok {
		t.Errorf("section line offered at top level:\n%s", js)
	}
}
