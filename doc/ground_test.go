package doc

import (
	"strings"
	"testing"
)

func TestGrounding(t *testing.T) {
	s, _ := ParseSchema([]byte(`{"invoice_number":"string","date":"date","po_number":"string"}`))
	ex := Extract(sampleDoc(), s, DefaultExtractOptions())
	m := ex.Sources["invoice_number"]
	if m.Page != 1 || m.BBox == nil || m.BBox.Y0 != 110 || m.Line != "Invoice No: INV-2024-0042" {
		t.Errorf("citation: %+v", m)
	}
	if m.Confidence < 0.95 || m.Review {
		t.Errorf("confidence: %+v", m)
	}
	if miss := ex.Sources["po_number"]; miss.Method != "missing" || !miss.Review {
		t.Errorf("missing field should need review: %+v", miss)
	}
}

func TestSuggestSchema(t *testing.T) {
	d := sampleDoc()
	ex := Extract(d, nil, DefaultExtractOptions())
	fields := SuggestSchema(d, ex, true)
	js := string(SchemaJSON(fields))
	for _, want := range []string{`"invoice_number": {"type": "string", "labels": ["Invoice No"]}`, `"date": {"type": "date"`, `"line_items": {"type": "array"`, `"price": {"type": "money"`} {
		if !strings.Contains(js, want) {
			t.Errorf("suggested schema missing %s:\n%s", want, js)
		}
	}
	// The suggestion must round-trip: parse it and extract with it.
	s, err := ParseSchema([]byte(js))
	if err != nil {
		t.Fatal(err)
	}
	ex = Extract(d, s, DefaultExtractOptions())
	if ex.Fields["invoice_number"] != "INV-2024-0042" || len(ex.Fields["line_items"].([]map[string]any)) != 2 {
		t.Errorf("round trip: %v", ex.Fields)
	}
}
