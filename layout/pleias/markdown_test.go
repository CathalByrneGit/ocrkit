package pleias

import "testing"

func TestMarkdownFixtures(t *testing.T) {
	for _, name := range engineFixtures {
		f := readFixtureJSON(t, name)
		if got := Markdown(f.Doc.Elements, false); got != f.Markdown {
			t.Errorf("%s:\ngot  %q\nwant %q", name, got, f.Markdown)
		}
	}
}

func TestBalanceMath(t *testing.T) {
	for in, want := range map[string]string{"a $x$ b $": "a $x$ b ", "$$y$$": "$$y$$", "no math": "no math"} {
		if got := balanceMath(in); got != want {
			t.Errorf("balanceMath(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestJoinHyphen(t *testing.T) {
	ls := []any{map[string]any{"text": "exam-"}, map[string]any{"text": "ple"}}
	if got := joinLines(ls); got != "example" {
		t.Errorf("joinLines = %q, want example", got)
	}
	ls = []any{map[string]any{"text": "Exam-"}, map[string]any{"text": "Ple"}}
	if got := joinLines(ls); got != "Exam- Ple" {
		t.Errorf("joinLines = %q, want %q", got, "Exam- Ple")
	}
}

func TestMarkdownEscapes(t *testing.T) {
	els := []map[string]any{{"type": "table", "grid_ok": true, "n_rows": 1, "header_rows": 0,
		"cells": []any{map[string]any{"row": 0, "col": 0, "text": `a<b & "c" 'd'`}}}}
	want := "<table><tbody><tr><td>a&lt;b &amp; &quot;c&quot; &#x27;d&#x27;</td></tr></tbody></table>\n"
	if got := Markdown(els, false); got != want {
		t.Errorf("got %q, want %q", got, want)
	}
}
