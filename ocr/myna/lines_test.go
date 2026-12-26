package myna

import (
	"os"
	"testing"
	"unicode/utf8"
)

type refSeg struct {
	Text  string    `json:"text"`
	Box   []float64 `json:"box"`
	Conf  float64   `json:"conf"`
	Hand  bool      `json:"hw"`
	Src   string    `json:"src"`
	Words [][]any   `json:"words"`
	Alt   string    `json:"alt"`
}

func sameBox(a [4]float32, b []float64, tol float64) bool {
	return near(float64(a[0]), b[0], tol) && near(float64(a[1]), b[1], tol) && near(float64(a[2]), b[2], tol) && near(float64(a[3]), b[3], tol)
}

func TestPagesReadAsMynaReadsThem(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to the Myna model directory")
	}
	var ref []struct {
		Page  string   `json:"page"`
		Lines []refSeg `json:"lines"`
	}
	load(t, "testdata/route_pages.json", &ref)
	e, err := openLines(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, page := range ref {
		got, err := e.lines(readGray(t, "../../"+page.Page))
		if err != nil {
			t.Fatal(err)
		}
		used := make([]bool, len(got))
		placed, same, words := 0, 0, 0
		for _, want := range page.Lines {
			for i, s := range got {
				if used[i] || !sameBox(s.box, want.Box, 1) {
					continue
				}
				used[i] = true
				placed++
				if s.text != want.Text || s.src != want.Src {
					t.Logf("%s: %s %q (%.3f), want %s %q (%.3f)", page.Page, s.src, s.text, s.conf, want.Src, want.Text, want.Conf)
					break
				}
				same++
				if len(s.words) != len(want.Words) || s.alt != want.Alt || s.hand != want.Hand {
					t.Logf("%s: %q has %d words (want %d), alt %q (want %q)", page.Page, s.text, len(s.words), len(want.Words), s.alt, want.Alt)
					break
				}
				words++
				break
			}
		}
		t.Logf("%s: %d lines (want %d), %d in place, %d same text and reader, %d same words, %d characters", page.Page, len(got), len(page.Lines), placed, same, words, chars(got))
		n := len(page.Lines)
		// one line a page may differ: two probabilities close enough for
		// goonnx and onnxruntime to order them differently
		if len(got) != n || placed != n || same < n-1 || words < n-1 {
			t.Errorf("%s: differs from Myna", page.Page)
		}
	}
}

func chars(s []segment) (n int) {
	for _, l := range s {
		n += utf8.RuneCountInString(l.text)
	}
	return n
}
