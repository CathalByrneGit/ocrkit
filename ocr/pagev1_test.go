package ocr

import (
	"image"
	"image/color"
	"math"
	"reflect"
	"testing"
)

func TestPaddleTxtClasses(t *testing.T) {
	got, err := PaddleTxtClasses([]byte("a\r\n'\r\n🇮🇪\r\n \r\n"))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"a", "'", "🇮🇪", " "}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
	for _, bad := range []string{"", "\n", "a\n\nb\n"} {
		if _, err := PaddleTxtClasses([]byte(bad)); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

func TestPaddleYmlClasses(t *testing.T) {
	yml := "Global:\n  model_name: x\nPostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - a\n  - ''''\n  - ' '\n  - '#'\n  - 🇮🇪\n"
	got, err := PaddleYmlClasses([]byte(yml))
	if err != nil {
		t.Fatal(err)
	}
	if want := []string{"a", "'", " ", "#", "🇮🇪"}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q, want %q", got, want)
	}
	for _, bad := range []string{
		"x: 1\n",            // no character_dict
		"character_dict:\n", // nothing after it
		"character_dict:\n  - a\ncharacter_dict:\n", // two of them
		"character_dict:\n  - a\nother: 1\n",        // something else after it
		"character_dict:\n  - ''\n",                 // empty class
	} {
		if _, err := PaddleYmlClasses([]byte(bad)); err == nil {
			t.Errorf("%q: no error", bad)
		}
	}
}

func TestNearest(t *testing.T) {
	// 10 to 4: floor((i+.5)*2.5) = 1, 3, 6, 8
	var got []int
	for i := range 4 {
		got = append(got, nearest(i, 10, 4))
	}
	if want := []int{1, 3, 6, 8}; !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	if nearest(2, 3, 3) != 2 {
		t.Fatal("same size is not the identity")
	}
}

func TestPageValueComposites(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	img.SetNRGBA(0, 0, color.NRGBA{R: 0, G: 255, B: 51, A: 255})
	img.SetNRGBA(1, 0, color.NRGBA{R: 0, G: 0, B: 0, A: 51}) // 20% black over white
	p := pageOf(img)
	near := func(a, b float64) bool { return math.Abs(a-b) < 1e-9 }
	if !near(p.value(0, 0, 0), 0) || !near(p.value(0, 0, 1), 1) || !near(p.value(0, 0, 2), 0.2) {
		t.Fatalf("opaque pixel %v %v %v", p.value(0, 0, 0), p.value(0, 0, 1), p.value(0, 0, 2))
	}
	if !near(p.value(1, 0, 0), 0.8) {
		t.Fatalf("translucent black on white: %v, want 0.8", p.value(1, 0, 0))
	}
}

func TestV1Boxes(t *testing.T) {
	const w, h = 20, 10
	prob := make([]float32, w*h)
	fill := func(x0, y0, x1, y1 int, v float32) {
		for y := y0; y < y1; y++ {
			for x := x0; x < x1; x++ {
				prob[y*w+x] = v
			}
		}
	}
	fill(1, 1, 7, 4, 0.9)                                 // 6x3: kept
	fill(10, 1, 12, 9, 0.9)                               // 2 wide: too small
	fill(14, 1, 18, 5, 0.35)                              // above Thresh, mean under BoxThresh
	prob[7*w+2], prob[8*w+3], prob[9*w+4] = 0.9, 0.9, 0.9 // diagonal: one 3x3 component
	prob[7*w+3], prob[8*w+2] = 0.2, 0.2                   // below Thresh, but counted in its box's mean
	got := v1Boxes(prob, w, h, PageV1Defaults)
	pad := func(bw, bh float64) float64 { return 1.5 * bw * bh / (2 * (bw + bh)) }
	p1, p2 := pad(6, 3), pad(3, 3)
	want := [][4]float64{{1 - p1, 1 - p1, 7 + p1, 4 + p1}}
	// the diagonal's mean is (3*.9 + 2*.2)/9 = 0.344: dropped
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	prob[7*w+3], prob[8*w+2], prob[7*w+4], prob[9*w+2] = 0.9, 0.9, 0.9, 0.9 // mean now (7*.9+.0*2)/9 = 0.7
	got = v1Boxes(prob, w, h, PageV1Defaults)
	want = append(want, [4]float64{2 - p2, 7 - p2, 5 + p2, 10 + p2})
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %v, want %v", got, want)
	}
}

func TestOrderV1(t *testing.T) {
	l := func(x0, y0, x1, y1 int, s string) PageLine { return PageLine{Text: s, X0: x0, Y0: y0, X1: x1, Y1: y1} }
	in := []PageLine{
		l(50, 52, 90, 72, "row2 right"),
		l(0, 0, 40, 20, "row1 left"),
		l(50, 4, 90, 24, "row1 right"), // centre 14: 4 below 10, under 0.45*20
		l(0, 50, 40, 70, "row2 left"),
		l(0, 20, 40, 40, "row1b"),            // centre 30: 20 below 10, a new row
		l(0, 48, 40, 74, "row2 left taller"), // lower centre, higher top: the top edge decides,
	}
	var got []string
	for _, x := range orderV1(in) {
		got = append(got, x.Text)
	}
	want := []string{"row1 left", "row1 right", "row1b", "row2 left taller", "row2 left", "row2 right"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("got %q\nwant %q", got, want)
	}
}
