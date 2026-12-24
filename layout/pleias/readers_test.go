package pleias

import (
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func readerPNG(t *testing.T, name string) image.Image {
	t.Helper()
	f, err := os.Open(filepath.Join("testdata", "readers", name))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	img, err := png.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	return img
}

func readerJSON(t *testing.T, name string, v any) {
	t.Helper()
	b, err := os.ReadFile(filepath.Join("testdata", "readers", name))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		t.Fatal(err)
	}
}

func TestMathText(t *testing.T) {
	parts := [][]string{{"<pad>"}, {"<bos>"}, {"<eos>"}, {"<unk>"}, {"$"}, {`\alpha`}, {"x"}, {`\cont`}}
	if got := mathText([]int{7, 4, 5, 6, 4}, parts); got != `$\alpha x$` {
		t.Fatalf("got %q", got)
	}
}

func TestMathParts(t *testing.T) {
	parts, err := mathParts([]string{"a", "b"}, [][]int{{0, 1, 2}, {2, 0, 3}})
	if err != nil || !reflect.DeepEqual(parts[3], []string{"a", "b", "a"}) {
		t.Fatalf("%v %v", parts, err)
	}
	if _, err := mathParts([]string{"a"}, [][]int{{0, 0, 5}}); err == nil {
		t.Fatal("accepted a merge out of order")
	}
}

// Frames: blank, "\alpha", repeat, blank, "x", the empty class, "1".
func TestHandDecode(t *testing.T) {
	chars := []string{`\alpha`, "x", "1"}
	ids := []int{0, 2, 2, 0, 3, 1, 4}
	logits := make([]float32, len(ids)*5)
	for i, id := range ids {
		logits[i*5+id] = 10
	}
	text, conf, err := handDecode(logits, 5, len(ids), chars)
	if err != nil || text != `\alpha x1` {
		t.Fatalf("%q %v", text, err)
	}
	want := math.Exp(10) / (math.Exp(10) + 4)
	if math.Abs(conf-want) > 1e-9 {
		t.Fatalf("confidence %v, want %v", conf, want)
	}
}

// R's rgb_input composites alpha on white; gray is round(255*luma).
func TestReaderGray(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 3, 1))
	img.SetNRGBA(0, 0, color.NRGBA{255, 0, 0, 255})
	img.SetNRGBA(1, 0, color.NRGBA{0, 0, 0, 0})
	img.SetNRGBA(2, 0, color.NRGBA{0, 255, 0, 255})
	if g := readerGray(img); !reflect.DeepEqual(g.Pix, []uint8{76, 255, 150}) {
		t.Fatalf("got %v", g.Pix)
	}
}

func TestQuantile(t *testing.T) {
	v := []uint8{10, 20, 30, 40, 50}
	if q := quantile(v, .8); math.Abs(q-42) > 1e-9 { // R type 7
		t.Fatalf("got %v", q)
	}
}

func testReaders(t *testing.T) *Readers {
	t.Helper()
	return NewReaders(bundleDir(t))
}

func TestHandwritingLineFixture(t *testing.T) {
	r := testReaders(t)
	var want struct {
		Text       string
		Confidence float64
	}
	readerJSON(t, "hw.json", &want)
	got, err := r.HandwritingLine(readerPNG(t, "hw.png"))
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != want.Text || math.Abs(got.Confidence-want.Confidence) > 1e-5 {
		t.Fatalf("%q %v, want %q %v", got.Text, got.Confidence, want.Text, want.Confidence)
	}
	if _, err := r.HandwritingLine(image.NewGray(image.Rect(0, 0, 100, 40))); err == nil {
		t.Fatal("accepted a 40 px crop")
	}
}

func TestMathLineFixture(t *testing.T) {
	r := testReaders(t)
	var want struct {
		Text       string
		Confidence float64
	}
	readerJSON(t, "math.json", &want)
	got, err := r.MathLine(readerPNG(t, "math.png"))
	if err != nil {
		t.Fatal(err)
	}
	if got.Text != want.Text || math.Abs(got.Confidence-want.Confidence) > 1e-5 || !got.Ended {
		t.Fatalf("%+v, want %q %v", got, want.Text, want.Confidence)
	}
	if _, err := r.MathLine(image.NewGray(image.Rect(0, 0, 100, 40))); err == nil {
		t.Fatal("accepted a 40 px crop")
	}
}

// LineNet's regions match the reference one to one within 3 px an edge, as
// ocrformulas' comparison requires.
func TestHandwritingPageFixture(t *testing.T) {
	r := testReaders(t)
	var want struct{ Boxes [][]float64 }
	readerJSON(t, "linenet.json", &want)
	got, err := r.HandwritingPage(readerPNG(t, "invoice.png"))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want.Boxes) {
		t.Fatalf("%d lines, want %d", len(got), len(want.Boxes))
	}
	used := make([]bool, len(got))
	for _, w := range want.Boxes {
		found := false
		for i, l := range got {
			b := []float64{l.Box.X0, l.Box.Y0, l.Box.X1, l.Box.Y1}
			d := 0.0
			for k := range b {
				d = math.Max(d, math.Abs(b[k]-w[k]))
			}
			if d <= 3 && !used[i] {
				used[i], found = true, true
				break
			}
		}
		if !found {
			t.Errorf("no line matches %v", w)
		}
	}
	for _, l := range got {
		t.Logf("%.0f %q %.3f", l.Box, l.Text, l.Confidence)
	}
}
