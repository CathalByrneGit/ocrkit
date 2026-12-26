package myna

import (
	"os"
	"testing"
)

func TestLexiconMatchesMyna(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to the Myna model directory")
	}
	var ref struct {
		Latin []struct {
			Word                           string
			In, Common, Prefix, Suspicious bool
		}
		W []struct {
			Word, Visual          string
			In, Suspicious, Needs bool
		}
		Needs []struct {
			Text                string
			Needs, Sure, Unsure bool
		}
		Harm []struct {
			L, H string
			Harm int
		}
	}
	load(t, "testdata/lexicon_ops.json", &ref)
	latin, err := openWords(dir, "lexicon_L.lx", true)
	if err != nil {
		t.Fatal(err)
	}
	other, err := openWords(dir, "lexicon_W", false)
	if err != nil {
		t.Fatal(err)
	}
	l, w := &lexicon{words: latin, latin: true}, &lexicon{words: other}
	for _, c := range ref.Latin {
		in, common := latin.lookup(c.Word)
		got := []bool{in, common, latin.hasPrefix(c.Word), l.suspicious(c.Word)}
		want := []bool{c.In, c.Common, c.Prefix, c.Suspicious}
		for i := range got {
			if got[i] != want[i] {
				t.Errorf("%q: in, common, prefix, suspicious = %v, want %v", c.Word, got, want)
				break
			}
		}
	}
	for _, c := range ref.W {
		v := toVisual(c.Word)
		in, _ := other.lookup(v)
		if v != c.Visual || in != c.In || w.suspicious(v) != c.Suspicious || w.needs(c.Word, nil) != c.Needs {
			t.Errorf("%+q: visual %+q in %v suspicious %v needs %v, want %+q %v %v %v",
				c.Word, v, in, w.suspicious(v), w.needs(c.Word, nil), c.Visual, c.In, c.Suspicious, c.Needs)
		}
	}
	confs := func(text string, v float64) (out []float64) {
		for range []rune(text) {
			out = append(out, v)
		}
		return out
	}
	for _, c := range ref.Needs {
		got := []bool{l.needs(c.Text, nil), l.needs(c.Text, confs(c.Text, 0.99)), l.needs(c.Text, confs(c.Text, 0.5))}
		if got[0] != c.Needs || got[1] != c.Sure || got[2] != c.Unsure {
			t.Errorf("%q: needs %v, want %v %v %v", c.Text, got, c.Needs, c.Sure, c.Unsure)
		}
	}
	for _, c := range ref.Harm {
		if got := l.harm(c.L, c.H); got != c.Harm {
			t.Errorf("harm(%q, %q) = %d, want %d", c.L, c.H, got, c.Harm)
		}
	}
}
