package pleias

// math1d.py's splice_prose: the maths reader's LaTeX with the accented words
// of the text reader's draft put back outside the formulas.

import (
	"regexp"
	"sort"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

var accentSpan = regexp.MustCompile(`^\s*\\(?:dot|ddot|hat|bar|tilde|vec|acute|grave|check|breve)\s*\{[^}]{1,16}\}\s*$`)

// foldASCII lowercases s and drops its accents.
func foldASCII(s string) []rune {
	var out []rune
	for _, r := range norm.NFKD.String(strings.ToLower(s)) {
		if norm.NFD.PropertiesString(string(r)).CCC() == 0 {
			out = append(out, r)
		}
	}
	return out
}

func hasForeignLetter(s string) bool {
	for _, r := range s {
		if r > 127 && unicode.IsLetter(r) {
			return true
		}
	}
	return false
}

type match struct{ a, b, n int }

// matchingBlocks is difflib.SequenceMatcher(autojunk=False)'s matching
// blocks, in order.
func matchingBlocks(a, b []rune) []match {
	at := map[rune][]int{}
	for j, r := range b {
		at[r] = append(at[r], j)
	}
	var out []match
	var walk func(alo, ahi, blo, bhi int)
	walk = func(alo, ahi, blo, bhi int) {
		best := match{alo, blo, 0}
		run := map[int]int{}
		for i := alo; i < ahi; i++ {
			next := map[int]int{}
			for _, j := range at[a[i]] {
				if j < blo || j >= bhi {
					continue
				}
				k := run[j-1] + 1
				next[j] = k
				if k > best.n {
					best = match{i - k + 1, j - k + 1, k}
				}
			}
			run = next
		}
		if best.n == 0 {
			return
		}
		walk(alo, best.a, blo, best.b)
		out = append(out, best)
		walk(best.a+best.n, ahi, best.b+best.n, bhi)
	}
	walk(0, len(a), 0, len(b))
	sort.Slice(out, func(i, j int) bool { return out[i].a < out[j].a })
	return out
}

func spliceProse(reading, draft string) string {
	if draft == "" || !strings.Contains(reading, "$") || !hasForeignLetter(draft) {
		return reading
	}
	parts := strings.Split(reading, "$")
	if len(parts)%2 == 0 {
		return reading
	}
	// one-accent formulas belong to the prose around them
	type seg struct {
		prose bool
		s     string
	}
	var segs []seg
	for k, p := range parts {
		if k%2 == 1 && !accentSpan.MatchString(p) {
			segs = append(segs, seg{false, p})
			continue
		}
		if k%2 == 1 {
			p = "$" + p + "$"
		}
		if n := len(segs); n > 0 && segs[n-1].prose {
			segs[n-1].s += p
		} else {
			segs = append(segs, seg{true, p})
		}
	}
	any := false
	var folded []rune
	for _, s := range segs {
		if s.prose {
			any = any || pyStrip(s.s) != ""
			folded = append(folded, foldASCII(s.s)...)
		} else {
			folded = append(folded, ' ')
		}
	}
	if !any {
		return reading
	}
	dfold := foldASCII(draft)
	blocks := matchingBlocks(folded, dfold)
	total := 0
	toDraft := map[int]int{}
	for _, m := range blocks {
		total += m.n
		for i := 0; i < m.n; i++ {
			toDraft[m.a+i] = m.b + i
		}
	}
	if 2*float64(total)/float64(len(folded)+len(dfold)) < 0.45 {
		return reading
	}
	dr := []rune(draft)
	var source []int // draft index of each folded rune
	for i, r := range dr {
		for range foldASCII(string(r)) {
			source = append(source, i)
		}
	}
	var out strings.Builder
	pos := 0
	for _, s := range segs {
		if !s.prose {
			out.WriteString("$" + s.s + "$")
			pos++
			continue
		}
		n := len(foldASCII(s.s))
		var mapped []int
		for k := pos; k < pos+n; k++ {
			if j, ok := toDraft[k]; ok {
				mapped = append(mapped, j)
			}
		}
		pos += n
		if len(mapped) >= max(2, int(0.6*float64(n))) {
			d0 := source[min(mapped[0], len(source)-1)]
			d1 := source[min(mapped[len(mapped)-1], len(source)-1)] + 1
			cand := string(dr[d0:d1])
			if hasForeignLetter(cand) && !hasForeignLetter(s.s) {
				lead := s.s[:len(s.s)-len(strings.TrimLeftFunc(s.s, pyIsSpace))]
				trail := s.s[len(strings.TrimRightFunc(s.s, pyIsSpace)):]
				out.WriteString(lead + pyStrip(cand) + trail)
				continue
			}
		}
		out.WriteString(s.s)
	}
	return out.String()
}
