package myna

import (
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	"golang.org/x/text/unicode/norm"
)

// Repairs of what the CJK readers and the L reader typically get wrong.

// glyphs are a line's emitted characters with each one's confidence, frame and
// position.
type glyphs struct {
	chars     []string
	confs, xs []float64
	frames    []int
}

func (g *glyphs) insert(i int, c string, frame int) {
	j := min(i, len(g.chars)-1)
	g.confs = slices.Insert(g.confs, i, g.confs[min(i, len(g.confs)-1)])
	g.xs = slices.Insert(g.xs, i, g.xs[j])
	g.frames = slices.Insert(g.frames, i, frame)
	g.chars = slices.Insert(g.chars, i, c)
}

func (g *glyphs) remove(i int) {
	g.chars, g.confs = slices.Delete(g.chars, i, i+1), slices.Delete(g.confs, i, i+1)
	g.xs, g.frames = slices.Delete(g.xs, i, i+1), slices.Delete(g.frames, i, i+1)
}

// Look-alike ideographs compete under a character bigram model.
const (
	lmWeight  = 0.5
	lmSure    = 0.95
	lmGain    = 1.0
	lmUnigram = 5.0
)

type charLM struct {
	uni           map[int64]int64
	bigram        []int64 // sorted keys: first << 21 | second
	counts        []int64
	total, unique float64
}

func ints(a array, path string) ([]int64, error) {
	var out []int64
	switch a.descr {
	case "<i8":
		for i := 0; i+8 <= len(a.data); i += 8 {
			out = append(out, int64(binary.LittleEndian.Uint64(a.data[i:])))
		}
	case "<i4":
		for i := 0; i+4 <= len(a.data); i += 4 {
			out = append(out, int64(int32(binary.LittleEndian.Uint32(a.data[i:]))))
		}
	default:
		return nil, fmt.Errorf("myna: %s: not integers", path)
	}
	return out, nil
}

func openCharLM(dir string) (*charLM, error) {
	path := filepath.Join(dir, "charlm_C.npz")
	z, err := loadNPZ(path)
	if err != nil {
		return nil, err
	}
	var v [4][]int64
	for i, name := range []string{"uni_k", "uni_c", "bi_k", "bi_c"} {
		if v[i], err = ints(z[name], path); err != nil {
			return nil, err
		}
	}
	if len(v[0]) != len(v[1]) || len(v[2]) != len(v[3]) {
		return nil, fmt.Errorf("myna: %s: not a bigram model", path)
	}
	lm := &charLM{uni: map[int64]int64{}, bigram: v[2], counts: v[3], unique: float64(len(v[0]) + 1)}
	for i, k := range v[0] {
		lm.uni[k] = v[1][i]
		lm.total += float64(v[1][i])
	}
	return lm, nil
}

func isIdeo(c string) bool {
	r := []rune(c)
	return len(r) == 1 && r[0] >= 0x3400 && r[0] <= 0x9fff
}

// logP is log P(b | a), interpolated with the unigram; a may be anything.
func (m *charLM) logP(a, b string) float64 {
	pu := (float64(m.uni[int64(first(b))]) + 1) / (m.total + m.unique)
	if !isIdeo(a) {
		return math.Log(pu)
	}
	n := 0.0
	if i, ok := slices.BinarySearch(m.bigram, int64(first(a))<<21|int64(first(b))); ok {
		n = float64(m.counts[i])
	}
	return math.Log((n + lmUnigram*pu) / (float64(m.uni[int64(first(a))]) + lmUnigram))
}

// fix replaces doubtful ideographs by a better look-alike from their frame.
func (m *charLM) fix(g *glyphs, f frames, chars []string) {
	out := slices.Clone(g.chars)
	for j, c := range g.chars {
		if !isIdeo(c) || g.confs[j] >= lmSure {
			continue
		}
		prev, next := "", ""
		if j > 0 {
			prev = out[j-1]
		}
		if j+1 < len(g.chars) {
			next = g.chars[j+1]
		}
		best, bs, base, scored, based := c, 0.0, 0.0, false, false
		t := g.frames[j]
		for i := t * f.k; i < (t+1)*f.k; i++ {
			cls := int(f.class[i])
			if cls <= 0 || cls > len(chars) || !isIdeo(chars[cls-1]) {
				continue
			}
			a := chars[cls-1]
			s := m.logP(prev, a)
			if isIdeo(next) {
				s += m.logP(a, next)
			}
			s = float64(f.value[i]) + lmWeight*s
			if a == c {
				base, based = s, true
			}
			if !scored || s > bs {
				best, bs, scored = a, s, true
			}
		}
		if based && best != c && bs >= base+lmGain {
			out[j] = best
		}
	}
	g.chars = out
}

// Hangul is read as conjoining jamo; malformed runs are put right so that
// they join into syllables.
const (
	leadProb      = 0.02
	ieung, vowelI = "\u110b", "\u1175"
)

var compoundVowels = map[string]string{
	"\u1169\u1161": "\u116a", "\u1169\u1162": "\u116b", "\u1169\u1175": "\u116c",
	"\u116e\u1165": "\u116f", "\u116e\u1166": "\u1170", "\u116e\u1175": "\u1171",
	"\u1173\u1175": "\u1174",
}

// trailToLead maps a trailing consonant to the same consonant as a lead.
var trailToLead = func() map[string]string {
	m := map[string]string{}
	for i, j := range []int{0, 1, -1, 2, -1, -1, 3, 5, -1, -1, -1, -1, -1, -1, -1, 6, 7, -1, 9, 10, 11, 12, 14, 15, 16, 17, 18} {
		if j >= 0 {
			m[string(rune(0x11a8+i))] = string(rune(0x1100 + j))
		}
	}
	return m
}()

func jamoKind(c string) byte {
	r := []rune(c)
	switch {
	case len(r) != 1:
	case r[0] >= 0x1100 && r[0] <= 0x1112:
		return 'L'
	case r[0] >= 0x1161 && r[0] <= 0x1175:
		return 'V'
	case r[0] >= 0x11a8 && r[0] <= 0x11c2:
		return 'T'
	}
	return 0
}

// repairHangul needs the line's best classes for every frame.
func repairHangul(g *glyphs, f frames, chars []string) {
	if !slices.ContainsFunc(g.chars, func(c string) bool { return jamoKind(c) != 0 }) {
		return
	}
	total := len(f.class) / f.k
	// the best jamo of a kind among the frames a to b
	find := func(a, b int, kind byte) (string, float64) {
		best, score := "", -1e9
		for i := max(a, 0) * f.k; i < min(b, total)*f.k; i++ {
			c := int(f.class[i])
			if c > 0 && c <= len(chars) && jamoKind(chars[c-1]) == kind && float64(f.value[i]) > score {
				best, score = chars[c-1], float64(f.value[i])
			}
		}
		return best, score
	}
	likely := math.Log(leadProb)
	kindAt := func(i int) byte {
		if i < 0 || i >= len(g.chars) {
			return 0
		}
		return jamoKind(g.chars[i])
	}
	latin := func(c string) bool {
		return len(c) == 1 && c[0] < 128 && (unicode.IsLetter(rune(c[0])) || unicode.IsDigit(rune(c[0])))
	}
	for i := 0; i < len(g.chars); i++ {
		prev := kindAt(i - 1)
		switch jamoKind(g.chars[i]) {
		case 'V':
			if prev == 'V' {
				m := compoundVowels[g.chars[i-1]+g.chars[i]]
				if m != "" || g.chars[i-1] == g.chars[i] {
					if m != "" {
						g.chars[i-1] = m
					}
					g.remove(i)
					i--
					continue
				}
			}
			if prev == 'L' {
				continue
			}
			p, after := "", 0
			if i > 0 {
				p, after = g.chars[i-1], g.frames[i-1]+1
			}
			if prev == 'T' && trailToLead[g.chars[i-1]] != "" && i > 1 && (kindAt(i-2) == 'V' || kindAt(i-2) == 'T') {
				g.chars[i-1] = trailToLead[g.chars[i-1]] // the trail leads the next syllable
				continue
			}
			if latin(p) {
				if c, v := find(g.frames[i-1], g.frames[i-1]+1, 'L'); c != "" && v >= likely {
					g.chars[i-1] = c // a Latin look-alike of the lead
					continue
				}
			}
			c, _ := find(after, g.frames[i], 'L')
			if c == "" {
				c = ieung
			}
			g.insert(i, c, max(after, g.frames[i]-1))
			i++
		case 'T':
			next := kindAt(i + 1)
			switch {
			case prev == 'L': // the vowel is missing, or was read as this trail
				own, score := find(g.frames[i], g.frames[i]+1, 'V')
				if next == 'T' && own != "" && score >= likely {
					g.chars[i] = own
					continue
				}
				c, _ := find(g.frames[i-1], g.frames[i]+1, 'V')
				if c == "" {
					c = vowelI
				}
				g.insert(i, c, g.frames[i-1])
				i++
			case next == 'V' && trailToLead[g.chars[i]] != "" && prev != 'V':
				g.chars[i] = trailToLead[g.chars[i]]
			case prev == 'T' && (g.chars[i-1] == g.chars[i] || next != 'V'):
				g.remove(i)
				i--
			}
		case 'L':
			if kindAt(i+1) != 'V' {
				to := total
				if i+1 < len(g.chars) {
					to = g.frames[i+1]
				}
				if c, _ := find(g.frames[i], to, 'V'); c != "" {
					g.insert(i+1, c, g.frames[i])
					i++
				}
			}
		}
	}
}

// Latin, Cyrillic and Greek share look-alike letters; each word is put in one
// script.
const (
	scriptNone = iota
	latn
	cyrl
	grek

	strongMin   = 5
	strongShare = 0.7
)

// lookAlikes[from][to] replaces a letter of one script by its twin in another.
var lookAlikes = func() (m [4][4]map[rune]rune) {
	add := func(from, to int, a, b string) {
		m[from][to], m[to][from] = map[rune]rune{}, map[rune]rune{}
		y := []rune(b)
		for i, r := range []rune(a) {
			m[from][to][r], m[to][from][y[i]] = y[i], r
		}
	}
	add(cyrl, latn, "АВСЕНКМОРТХУаеосрхуіІјѕп", "ABCEHKMOPTXYaeocpxyiIjsn")
	add(grek, latn, "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧον", "ABEZHIKMNOPTYXov")
	add(grek, cyrl, "ΑΒΕΗΚΜΟΡΤΧο", "АВЕНКМОРТХо")
	return m
}()

var ambiguous = func() map[rune]bool {
	out := map[rune]bool{}
	for _, row := range lookAlikes {
		for _, m := range row {
			for r := range m {
				out[r] = true
			}
		}
	}
	return out
}()

func scriptOf(r rune) int {
	switch {
	case !unicode.IsLetter(r):
	case r >= 0x400 && r <= 0x52f:
		return cyrl
	case r >= 0x370 && r <= 0x3ff || r >= 0x1f00 && r <= 0x1fff:
		return grek
	case r < 0x250 || r >= 0x1e00 && r <= 0x1eff:
		return latn
	}
	return scriptNone
}

// majorScript is the script with most letters that have no twin elsewhere;
// strong asks for enough of them.
func majorScript(rs []rune, strong bool) int {
	var n [4]int
	var seen []int
	total := 0
	for _, r := range rs {
		if s := scriptOf(r); s != scriptNone && !ambiguous[r] {
			if n[s] == 0 {
				seen = append(seen, s)
			}
			n[s]++
			total++
		}
	}
	best := scriptNone
	for _, s := range seen {
		if best == scriptNone || n[s] > n[best] {
			best = s
		}
	}
	if strong && best != scriptNone && (n[best] < strongMin || float64(n[best]) < strongShare*float64(total)) {
		return scriptNone
	}
	return best
}

// monotonic drops a Greek letter's breathing, keeping its accent.
func monotonic(r rune) rune {
	d := []rune(norm.NFD.String(string(r)))
	if len(d) == 1 || !slices.ContainsFunc(d[1:], func(m rune) bool { return m == 0x313 || m == 0x314 }) {
		return r
	}
	keep := []rune{d[0]}
	for _, m := range d[1:] {
		if m == 0x301 || m == 0x308 {
			keep = append(keep, m)
		}
	}
	if out := []rune(norm.NFC.String(string(keep))); len(out) == 1 {
		return out[0]
	}
	return r
}

func fixScripts(text string) string {
	if text == "" {
		return text
	}
	rs := []rune(text)
	line := majorScript(rs, true)
	inWord := func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }
	for i := 0; i < len(rs); {
		if !inWord(rs[i]) {
			i++
			continue
		}
		j := i
		var letters []rune
		digit := false
		for ; j < len(rs) && inWord(rs[j]); j++ {
			if unicode.IsLetter(rs[j]) {
				letters = append(letters, rs[j])
			}
			digit = digit || unicode.IsDigit(rs[j])
		}
		word := rs[i:j]
		i = j
		if len(letters) == 0 {
			continue
		}
		to := majorScript(letters, false)
		switch {
		case to == scriptNone && digit, to == latn && digit:
			to = latn
		case to == scriptNone:
			to = line
		}
		if to == scriptNone {
			continue
		}
		for k, r := range word {
			if s := scriptOf(r); s != scriptNone && s != to {
				if x, ok := lookAlikes[s][to][r]; ok {
					word[k] = x
				}
			}
		}
	}
	// A Greek line with no grave, circumflex or iota subscript is modern: its
	// breathings are misreadings.
	greek, old := 0, false
	for _, r := range rs {
		if scriptOf(r) == grek {
			greek++
			old = old || strings.ContainsAny(string([]rune(norm.NFD.String(string(r)))[1:]), "\u0300\u0342\u0345")
		}
	}
	if greek >= 4 && !old {
		for i, r := range rs {
			if r >= 0x1f00 && r <= 0x1fff {
				rs[i] = monotonic(r)
			}
		}
	}
	return string(rs)
}

const cedillas, commas = "şţŞŢ", "șțȘȚ"

// fixCedillas gives a page's s and t one convention, cedilla or comma below,
// when one clearly prevails.
func fixCedillas(texts []string) {
	ced, com := 0, 0
	for _, t := range texts {
		ced += count(t, func(r rune) bool { return strings.ContainsRune(cedillas, r) })
		com += count(t, func(r rune) bool { return strings.ContainsRune(commas, r) })
	}
	if ced+com < 3 || ced == com || ced == 0 || com == 0 || float64(max(ced, com)) < 0.8*float64(ced+com) {
		return
	}
	from, to := []rune(cedillas), []rune(commas)
	if ced > com {
		from, to = to, from
	}
	for i, t := range texts {
		texts[i] = strings.Map(func(r rune) rune {
			if k := slices.Index(from, r); k >= 0 {
				return to[k]
			}
			return r
		}, t)
	}
}
