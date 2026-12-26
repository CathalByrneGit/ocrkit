package ocria

import (
	"slices"

	"golang.org/x/text/unicode/bidi"
)

// visualToLogical reorders a line read left to right into reading order: the
// Unicode bidirectional algorithm on a right-to-left paragraph without
// explicit embeddings, which is what LiteParse applies to recogniser output.
// Characters are reordered, not mirrored.
func visualToLogical(s string) string {
	rs := []rune(s)
	n := len(rs)
	orig := make([]bidi.Class, n)
	for i, r := range rs {
		p, _ := bidi.LookupRune(r)
		orig[i] = p.Class()
	}
	t := slices.Clone(orig)
	const sos = bidi.R // the paragraph is right to left
	// weak types
	prev := sos
	for i := range t { // W1
		if t[i] == bidi.NSM {
			t[i] = prev
		}
		prev = t[i]
	}
	strong := sos
	for i := range t { // W2, W3
		switch t[i] {
		case bidi.L, bidi.R:
			strong = t[i]
		case bidi.AL:
			strong = t[i]
			t[i] = bidi.R
		case bidi.EN:
			if strong == bidi.AL {
				t[i] = bidi.AN
			}
		}
	}
	for i := 1; i+1 < n; i++ { // W4
		if t[i] == bidi.ES && t[i-1] == bidi.EN && t[i+1] == bidi.EN {
			t[i] = bidi.EN
		}
		if t[i] == bidi.CS && t[i-1] == t[i+1] && (t[i-1] == bidi.EN || t[i-1] == bidi.AN) {
			t[i] = t[i-1]
		}
	}
	for i := 0; i < n; i++ { // W5
		if t[i] != bidi.ET {
			continue
		}
		j := i
		for j < n && t[j] == bidi.ET {
			j++
		}
		if i > 0 && t[i-1] == bidi.EN || j < n && t[j] == bidi.EN {
			for k := i; k < j; k++ {
				t[k] = bidi.EN
			}
		}
		i = j - 1
	}
	strong = sos
	for i := range t { // W6, W7
		switch t[i] {
		case bidi.ES, bidi.ET, bidi.CS:
			t[i] = bidi.ON
		case bidi.L, bidi.R:
			strong = t[i]
		case bidi.EN:
			if strong == bidi.L {
				t[i] = bidi.L
			}
		}
	}
	// the direction a resolved type pulls neutrals to; 0 is none
	dir := func(c bidi.Class) int {
		switch c {
		case bidi.L:
			return 'L'
		case bidi.R, bidi.EN, bidi.AN:
			return 'R'
		}
		return 0
	}
	// N0: paired brackets take one direction
	for _, p := range bracketPairs(rs, t) {
		var hasR, hasL bool
		for k := p[0] + 1; k < p[1]; k++ {
			switch dir(t[k]) {
			case 'R':
				hasR = true
			case 'L':
				hasL = true
			}
		}
		var to bidi.Class
		switch {
		case hasR:
			to = bidi.R
		case hasL:
			// the other direction inside: follow the context before
			to = bidi.R
			for k := p[0] - 1; k >= 0; k-- {
				if d := dir(t[k]); d != 0 {
					if d == 'L' {
						to = bidi.L
					}
					break
				}
			}
		default:
			continue
		}
		for _, at := range p {
			t[at] = to
			for k := at + 1; k < n && orig[k] == bidi.NSM; k++ {
				t[k] = to
			}
		}
	}
	// N1, N2 and the implicit levels
	level := make([]int, n)
	for i := 0; i < n; {
		if dir(t[i]) != 0 {
			level[i] = 1
			if t[i] != bidi.R {
				level[i] = 2
			}
			i++
			continue
		}
		j := i
		for j < n && dir(t[j]) == 0 {
			j++
		}
		before, after := int('R'), int('R')
		if i > 0 {
			before = dir(t[i-1])
		}
		if j < n {
			after = dir(t[j])
		}
		l := 1
		if before == 'L' && after == 'L' {
			l = 2
		}
		for ; i < j; i++ {
			level[i] = l
		}
	}
	// L1: separators, and white space before them or the line's end, go to
	// the paragraph level
	reset := true
	for i := n - 1; i >= 0; i-- {
		switch orig[i] {
		case bidi.B, bidi.S:
			level[i], reset = 1, true
		case bidi.WS, bidi.BN, bidi.FSI, bidi.LRI, bidi.RLI, bidi.PDI:
			if reset {
				level[i] = 1
			}
		default:
			reset = false
		}
	}
	// L2: everything is at level 1 or 2
	slices.Reverse(rs)
	slices.Reverse(level)
	for i := 0; i < n; {
		if level[i] < 2 {
			i++
			continue
		}
		j := i
		for j < n && level[j] >= 2 {
			j++
		}
		slices.Reverse(rs[i:j])
		i = j
	}
	return string(rs)
}

// bracketPairs finds matching brackets among the still neutral characters,
// ordered by their opening one.
func bracketPairs(rs []rune, t []bidi.Class) [][2]int {
	closing := map[rune]rune{'(': ')', '[': ']', '{': '}', '（': '）', '［': '］', '｛': '｝', '〈': '〉', '《': '》', '「': '」', '『': '』', '【': '】'}
	type open struct {
		want rune
		at   int
	}
	var stack []open
	var out [][2]int
	for i, r := range rs {
		if t[i] != bidi.ON {
			continue
		}
		if want, ok := closing[r]; ok {
			if len(stack) == 63 {
				break
			}
			stack = append(stack, open{want, i})
			continue
		}
		for k := len(stack) - 1; k >= 0; k-- {
			if stack[k].want == r {
				out = append(out, [2]int{stack[k].at, i})
				stack = stack[:k]
				break
			}
		}
	}
	slices.SortFunc(out, func(a, b [2]int) int { return a[0] - b[0] })
	return out
}
