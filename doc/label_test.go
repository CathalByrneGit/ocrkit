package doc

import (
	"testing"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

func labelDoc(lines ...string) *Document {
	var ls []ocr.Line
	for i, t := range lines {
		y := float64(40 + i*60)
		ls = append(ls, line(t, 40, y, 40+float64(len(t))*12, y+26))
	}
	return Analyze([]*ocr.Result{{Width: 900, Height: 100 + len(lines)*60, Lines: ls}})
}

func extractOne(t *testing.T, schema string, d *Document) map[string]any {
	t.Helper()
	s, err := ParseSchema([]byte(schema))
	if err != nil {
		t.Fatal(err)
	}
	return Extract(d, s, DefaultExtractOptions()).Fields
}

// A label that only occurs inside a sentence is not a label: "decision" in
// running text must not fill a field called decision with the words after it.
func TestLabelNotMatchedInsideProse(t *testing.T) {
	d := labelDoc(
		"Notice of intention to apply",
		"The authority may grant permission or refuse it, and a decision on the",
		"application will be made within eight weeks",
	)
	got := extractOne(t, `{"decision":"string","authority":"string"}`, d)
	if got["decision"] != nil {
		t.Errorf("decision filled from prose: %v", got["decision"])
	}
}

// Real labels keep working: at the start of a line, or followed by a colon.
func TestLabelStillMatchesRealLabels(t *testing.T) {
	d := labelDoc(
		"Planning Authority: Fingal County Council",
		"Decision Grant permission",
	)
	got := extractOne(t, `{"planning_authority":"string","decision":"string"}`, d)
	if got["planning_authority"] != "Fingal County Council" {
		t.Errorf("planning_authority: %v", got["planning_authority"])
	}
	if got["decision"] != "Grant permission" {
		t.Errorf("decision: %v", got["decision"])
	}
}

// The label must be a whole word: "decisions" is not "decision".
func TestLabelNeedsWordBoundary(t *testing.T) {
	d := labelDoc("Decisions pending: 4")
	got := extractOne(t, `{"decision":"string"}`, d)
	if got["decision"] != nil {
		t.Errorf("decision matched inside another word: %v", got["decision"])
	}
}

// A wrapped sentence whose line starts with the label's words is still prose.
func TestLabelNotMatchedAtStartOfWrappedSentence(t *testing.T) {
	d := labelDoc(
		"planning authority on payment of the prescribed fee within the period of 5 weeks",
		"Planning Authority: Dublin City Council",
	)
	got := extractOne(t, `{"planning_authority":"string"}`, d)
	if got["planning_authority"] != "Dublin City Council" {
		t.Errorf("planning_authority: %v", got["planning_authority"])
	}
}

// One date in the text must not fill every date field of a wide schema.
func TestLoneEntityNotSpreadAcrossFields(t *testing.T) {
	d := labelDoc("Development carried out after 1st October 1964 is not exempt")
	got := extractOne(t, `{"received_date":"date","decision_date":"date","expiry_date":"date"}`, d)
	for _, k := range []string{"received_date", "decision_date", "expiry_date"} {
		if got[k] != nil {
			t.Errorf("%s filled with the lone date: %v", k, got[k])
		}
	}
	// A single date field may still take the only date in the document.
	one := extractOne(t, `{"date":"date"}`, labelDoc("Issued 12/03/2024"))
	if one["date"] != "2024-03-12" {
		t.Errorf("single date field: %v", one["date"])
	}
}
