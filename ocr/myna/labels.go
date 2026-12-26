package myna

import (
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/text/unicode/bidi"
	"golang.org/x/text/unicode/norm"
)

// The recogniser emits characters as drawn: right-to-left text in visual
// order, vowel signs that sit left of their consonant before it, Hangul as
// jamo. labelText puts them back in reading order, keeping each character's
// position.
const (
	preBase    = "\u093f\u094e\u09bf\u09c7\u09c8\u0a3f\u0abf\u0b47\u0bc6\u0bc7\u0bc8\u0d46\u0d47\u0d48\u0dd9\u0ddb\u1031\u17c1\u17c2\u17c3"
	viramas    = "\u094d\u09cd\u0a4d\u0acd\u0b4d\u0bcd\u0c4d\u0ccd\u0d4d\u0dca\u1039\u103a\u17d2"
	nuktas     = "\u093c\u09bc\u0a3c\u0abc\u0b3c\u0cbc"
	joiners    = "\u200c\u200d"
	toneMarks  = "\u0ec8\u0ec9\u0eca\u0ecb\u0e48\u0e49\u0e4a\u0e4b"
	thaiNikhit = "\u0e4d"
	laoNiggahi = "\u0ecd"
)

// cluster is emitted characters and their positions, moved together.
type cluster struct {
	c []string
	x []float64
}

func (s *cluster) add(c string, x float64) { s.c, s.x = append(s.c, c), append(s.x, x) }

func in(c, set string) bool {
	r, n := utf8.DecodeRuneInString(c)
	return n == len(c) && n > 0 && strings.ContainsRune(set, r)
}

func first(c string) rune {
	r, n := utf8.DecodeRuneInString(c)
	if n == 0 {
		return ' '
	}
	return r
}

// isBase is a letter a Brahmic vowel sign can sit on.
func isBase(c string) bool {
	r := first(c)
	return utf8.RuneCountInString(c) == 1 && unicode.Is(unicode.Lo, r) && r >= 0x900 && r <= 0x17ff
}

// clusterEnd is the index just past the consonant cluster that starts at j.
func clusterEnd(t []string, j int) int {
	k := j + 1
	for k < len(t) && in(t[k], nuktas) {
		k++
	}
	for {
		m := k
		if m >= len(t) || !in(t[m], viramas) {
			return k
		}
		for m++; m < len(t) && in(t[m], joiners); m++ {
		}
		if m >= len(t) || !isBase(t[m]) {
			return k
		}
		for k = m + 1; k < len(t) && in(t[k], nuktas); k++ {
		}
	}
}

// toLogical moves each pre-base vowel sign after its cluster and joins the two
// halves of split vowels.
func toLogical(s cluster) cluster {
	if !slices.ContainsFunc(s.c, func(c string) bool { return in(c, preBase) }) {
		return s
	}
	t, p := slices.Clone(s.c), slices.Clone(s.x)
	for i := 0; i < len(t); i++ {
		if !in(t[i], preBase) || i+1 >= len(t) || !isBase(t[i+1]) {
			continue
		}
		e := clusterEnd(t, i+1)
		c, x := t[i], p[i]
		t, p = slices.Delete(t, i, i+1), slices.Delete(p, i, i+1)
		t, p = slices.Insert(t, e-1, c), slices.Insert(p, e-1, x)
		i = e - 1
	}
	var out cluster
	for i := 0; i < len(t); i++ {
		if i+1 < len(t) && in(t[i], preBase) {
			if j := norm.NFC.String(t[i] + t[i+1]); utf8.RuneCountInString(j) == 1 {
				out.add(j, (p[i]+p[i+1])/2)
				i++
				continue
			}
		}
		out.add(t[i], p[i])
	}
	return out
}

// splitVowels are the two-part vowel signs drawn on both sides.
const splitVowels = "\u09cb\u0b48\u0b4b\u0bca\u0bcb\u0d4a\u0d4b\u0ddc"

// toVisual is a word in the order it is drawn, the inverse of toLogical.
func toVisual(s string) string {
	if !strings.ContainsAny(s, preBase+splitVowels) {
		return s
	}
	var t []string
	for _, r := range s {
		part := string(r)
		if strings.ContainsRune(splitVowels, r) {
			part = norm.NFD.String(part)
		}
		for _, c := range part {
			t = append(t, string(c))
		}
	}
	for i := 1; i < len(t); i++ {
		if !in(t[i], preBase) {
			continue
		}
		j := i - 1
		for j > 0 && in(t[j], nuktas) {
			j--
		}
		if !isBase(t[j]) {
			continue
		}
		for { // back over virama (+ joiner) + consonant (+ nukta)
			k := j - 1
			for k > 0 && in(t[k], joiners) {
				k--
			}
			if k <= 0 || !in(t[k], viramas) {
				break
			}
			m := k - 1
			for m > 0 && in(t[m], nuktas) {
				m--
			}
			if m < 0 || !isBase(t[m]) {
				break
			}
			j = m
		}
		c := t[i]
		t = slices.Insert(slices.Delete(t, i, i+1), j, c)
	}
	return strings.Join(t, "")
}

// joinAM writes niggahita followed by AA or AM as the one AM character.
func joinAM(s cluster) cluster {
	var out cluster
	for i := 0; i < len(s.c); i++ {
		var am, aa string
		switch s.c[i] {
		case thaiNikhit:
			am, aa = "\u0e33", "\u0e32\u0e33"
		case laoNiggahi:
			am, aa = "\u0eb3", "\u0eb2\u0eb3"
		}
		if am != "" {
			j := i + 1
			for j < len(s.c) && in(s.c[j], toneMarks) {
				j++
			}
			if j < len(s.c) && in(s.c[j], aa) {
				for k := i + 1; k < j; k++ {
					out.add(s.c[k], s.x[k])
				}
				out.add(am, (s.x[i]+s.x[j])/2)
				i = j
				continue
			}
		}
		out.add(s.c[i], s.x[i])
	}
	return out
}

func isJamo(c string) bool { r := first(c); return r >= 0x1100 && r <= 0x11ff }

// joinJamo recombines Hangul jamo into syllables.
func joinJamo(s cluster) cluster {
	if !slices.ContainsFunc(s.c, isJamo) {
		return s
	}
	var out cluster
	for i := 0; i < len(s.c); {
		j := i + 1
		for j < len(s.c) && isJamo(s.c[j]) && isJamo(s.c[i]) &&
			utf8.RuneCountInString(norm.NFC.String(strings.Join(s.c[i:j+1], ""))) == 1 {
			j++
		}
		sum := 0.0
		for _, x := range s.x[i:j] {
			sum += x
		}
		out.add(norm.NFC.String(strings.Join(s.c[i:j], "")), sum/float64(j-i))
		i = j
	}
	return out
}

func bidiClass(c string) bidi.Class {
	p, _ := bidi.LookupRune(first(c))
	return p.Class()
}

func isRTL(c string) bool { k := bidiClass(c); return k == bidi.R || k == bidi.AL }

// reorderRTL turns a line with right-to-left letters from visual to reading
// order by runs: right-to-left runs reversed, the others kept, the order of
// the runs reversed. A neutral stays left-to-right only between two
// left-to-right neighbours.
func reorderRTL(s cluster) cluster {
	if !slices.ContainsFunc(s.c, isRTL) {
		return s
	}
	const neutral = 0
	kind := make([]byte, len(s.c))
	for i, c := range s.c {
		switch bidiClass(c) {
		case bidi.R, bidi.AL:
			kind[i] = 'R'
		case bidi.L, bidi.EN, bidi.AN:
			kind[i] = 'L'
		}
	}
	for i := range kind {
		if kind[i] != neutral {
			continue
		}
		side := func(from, step int) byte {
			for j := from; j >= 0 && j < len(kind); j += step {
				if kind[j] != neutral {
					return kind[j]
				}
			}
			return 'R'
		}
		if side(i-1, -1) == 'L' && side(i+1, 1) == 'L' {
			kind[i] = 'L'
		} else {
			kind[i] = 'R'
		}
	}
	var out cluster
	for j := len(kind); j > 0; {
		i := j - 1
		for i > 0 && kind[i-1] == kind[j-1] {
			i--
		}
		for k := range j - i {
			if kind[i] == 'R' {
				out.add(s.c[j-1-k], s.x[j-1-k])
			} else {
				out.add(s.c[i+k], s.x[i+k])
			}
		}
		j = i
	}
	return out
}

// labelText is the emitted characters in reading order, with their positions.
// visual says the recogniser also emits pre-base vowel signs where drawn.
func labelText(chars []string, xs []float64, visual bool) (string, []float64) {
	s := cluster{chars, xs}
	if visual {
		s = toLogical(s)
	}
	if slices.ContainsFunc(s.c, func(c string) bool { return c == thaiNikhit || c == laoNiggahi }) {
		s = joinAM(s)
	}
	s = reorderRTL(joinJamo(s))
	return strings.Join(s.c, ""), s.x
}
