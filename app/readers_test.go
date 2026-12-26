package app

import (
	"os"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/models"
)

// A reader that cannot run fails before any page is read, naming the fix.
func TestProcessPleiasReaderMissing(t *testing.T) {
	store := &models.Store{Dir: t.TempDir(), Offline: true}
	for _, r := range models.Readers {
		_, err := Process(store, Request{Data: []byte("x"), Spec: models.Spec{Model: r.ID}})
		want := "ocrkit models pull " + r.ID
		if r.ID == models.OcriaID { // the terms come first
			want = "ocrkit models pull -accept-license " + r.ID
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", r.ID, err)
		}
	}
}

func TestProcessPleiasReaderRejectsOverrides(t *testing.T) {
	store := &models.Store{Dir: t.TempDir(), Offline: true}
	_, err := Process(store, Request{Data: []byte("x"), Spec: models.Spec{Model: "pleias-printed", Rec: "rec.onnx"}})
	if err == nil || !strings.Contains(err.Error(), "-det") {
		t.Fatalf("%v", err)
	}
}

// With OCRKIT_MODELS holding the readers' files, the printed page reads
// into a document and the line reader into one line.
func TestProcessPleiasReaders(t *testing.T) {
	dir := os.Getenv("OCRKIT_MODELS")
	if dir == "" {
		t.Skip("OCRKIT_MODELS is not set")
	}
	store := &models.Store{Dir: dir, Offline: true}
	for _, c := range []struct{ model, file, want string }{
		{"pleias-printed", "../models/testdata/review/invoice.png", "| A-100 | Steel bracket | 4 |"},
		{"pleias-handwriting", "../models/testdata/review/invoice.png", "INV-2026-0042"},
		{"pleias-document", "../layout/pleias/testdata/engine/maths.png", `$V(r)<\frac`},
		{"pleias-handwriting-line", "../layout/pleias/testdata/readers/hw.png", "Invoice 12345"},
		{"pleias-math-line", "../layout/pleias/testdata/readers/math.png", "$$x+2=42$$"},
		{models.OcriaID, "../models/testdata/review/invoice.png", "INV-2026-0042"},
	} {
		if _, err := store.ReaderDir(c.model); err != nil {
			t.Logf("%s: not run: %v", c.model, err)
			continue
		}
		data, err := os.ReadFile(c.file)
		if err != nil {
			t.Fatal(err)
		}
		res, err := Process(store, Request{Data: data, Name: c.file, Spec: models.Spec{Model: c.model}})
		if err != nil {
			t.Errorf("%s: %v", c.model, err)
			continue
		}
		if !strings.Contains(res.Markdown, c.want) || res.Settings.ReviewBelow != 0.8 {
			t.Errorf("%s: review below %v\n%s", c.model, res.Settings.ReviewBelow, res.Markdown)
		}
	}
}
