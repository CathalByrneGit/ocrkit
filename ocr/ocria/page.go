package ocria

import (
	"math"
	"slices"
	"strings"
	"unicode"
)

func dist(a, b [2]float32) float32 { return norm(a[0]-b[0], a[1]-b[1]) }

// cropQuad straightens a line; tall ones are turned to read across.
func cropQuad(m *img, q quad) *img {
	w := max(int(max(dist(q[0], q[1]), dist(q[2], q[3]))), 2)
	h := max(int(max(dist(q[0], q[3]), dist(q[1], q[2]))), 2)
	dst := quad{{0, 0}, {float32(w), 0}, {float32(w), float32(h)}, {0, float32(h)}}
	c := warpCubic(m, perspective(q, dst), w, h)
	if float64(h)/float64(w) >= 1.5 {
		return c.rot90(1)
	}
	return c
}

func longLines(boxes []quad) int {
	n := 0
	for _, q := range boxes {
		x0, y0, x1, y1 := bounds(q)
		dx, dy := float64(x1)-float64(x0), float64(y1)-float64(y0)
		if dx >= 30 && dx >= 3*dy {
			n++
		}
	}
	return n
}

func looksSideways(boxes []quad) bool {
	return len(boxes) >= 15 && float64(longLines(boxes)) < 0.25*float64(len(boxes))
}

func mostlyTall(boxes []quad) bool {
	tall := 0
	for _, q := range boxes {
		x0, y0, x1, y1 := bounds(q)
		if y1-y0 > float32(1.5*(x1-x0)) {
			tall++
		}
	}
	return len(boxes) >= 4 && tall*10 >= len(boxes)*4
}

// readingFrame orders a quad's corners as the text reads, in the given
// page's coordinates (w0 wide).
func readingFrame(q quad, flip, sideways bool, w0 int) quad {
	p := q
	if flip {
		p = quad{p[2], p[3], p[0], p[1]}
	}
	if sideways {
		for i, pt := range p {
			p[i] = [2]float32{float32(float64(w0) - 1 - float64(pt[1])), pt[0]}
		}
	}
	return p
}

const gutterMin = 0.4

// splitGutters cuts boxes that run across a column gutter.
func splitGutters(m *img, boxes []quad) []quad {
	if len(boxes) < 3 {
		return boxes
	}
	gray := m.meanGray()
	gw, gh := gray.w, gray.h
	px := func(x, y int) byte { return gray.pix[y*gw+x] }
	type ext struct{ x0, y0, x1, y1 float64 }
	exts := make([]ext, len(boxes))
	for i, q := range boxes {
		x0, y0, x1, y1 := bounds(q)
		exts[i] = ext{float64(x0), float64(y0), float64(x1), float64(y1)}
	}
	clamp := func(v, hi int) int { return min(max(v, 0), hi) }
	var out []quad
	for i, q := range boxes {
		e := exts[i]
		h := e.y1 - e.y0
		tilt := math.Abs(float64(q[1][1]) - float64(q[0][1]))
		if h < 6 || e.x1-e.x0 < 4*h || tilt > 0.25*h {
			out = append(out, q)
			continue
		}
		ya := min(max(int(e.y0+0.15*h), 0), gh)
		yb := clamp(int(math.Ceil(e.y1-0.15*h)), gh)
		xa := max(int(e.x0), 0)
		xb := min(int(math.Ceil(e.x1)), gw)
		if yb <= ya || xb <= xa {
			out = append(out, q)
			continue
		}
		lo, hi := byte(255), byte(0)
		var hist [256]float64
		for y := ya; y < yb; y++ {
			for x := xa; x < xb; x++ {
				v := px(x, y)
				lo, hi = min(lo, v), max(hi, v)
				hist[v]++
			}
		}
		if int(hi)-int(lo) < 60 {
			out = append(out, q)
			continue
		}
		thr := otsu(&hist, float64((yb-ya)*(xb-xa)))
		rule := ruleColumns(px, xa, xb, e.y0, e.y1, gw, gh, thr)
		var idx []int // inked columns
		for x := xa; x < xb; x++ {
			if rule[x] {
				continue
			}
			for y := ya; y < yb; y++ {
				if px(x, y) < thr {
					idx = append(idx, x-xa)
					break
				}
			}
		}
		if len(idx) < 2 {
			out = append(out, q)
			continue
		}
		cy, tol := (e.y0+e.y1)/2, 0.6*h
		var cuts [][2]float64
		for g := 0; g+1 < len(idx); g++ {
			if float64(idx[g+1]-idx[g]) <= gutterMin*h {
				continue
			}
			a, b := float64(xa+idx[g]+1), float64(xa+idx[g+1])
			left, right := 0, 0
			for j, f := range exts {
				if j == i || !(math.Abs((f.y0+f.y1)/2-cy) < 25*h) || !(0.5*h < f.y1-f.y0) || !(f.y1-f.y0 < 2*h) {
					continue
				}
				if math.Abs(f.x0-b) < tol {
					left++
				}
				if math.Abs(f.x1-a) < tol {
					right++
				}
			}
			if left < 1 || right < 1 || left+right < 3 || a-e.x0 < 3*h {
				continue
			}
			margin := float64(max(int((b-a)*0.25), 1))
			sa, sb := int(a+margin), int(b-margin)
			if sb <= sa {
				continue
			}
			ok, bad := 0, 0
			for j, f := range exts {
				fh := f.y1 - f.y0
				if j == i || math.Abs((f.y0+f.y1)/2-cy) > 4*h || !(0.5*h < fh && fh < 2*h) {
					continue
				}
				if f.x1 <= float64(sa) || f.x0 >= float64(sb) {
					ok++
					continue
				}
				ra := clamp(int(f.y0+0.15*fh), gh)
				rb := clamp(int(math.Ceil(f.y1-0.15*fh)), gh)
				inked := false
				for y := ra; y < rb && !inked; y++ {
					for x := clamp(sa, gw); x < clamp(sb, gw); x++ {
						if !rule[x] && px(x, y) < thr {
							inked = true
							break
						}
					}
				}
				if inked {
					bad++
				} else {
					ok++
				}
			}
			if ok >= 2 && (bad == 0 || bad == 1 && ok >= 3) {
				cuts = append(cuts, [2]float64{a, b})
			}
		}
		if len(cuts) == 0 {
			out = append(out, q)
			continue
		}
		pad := 0.15 * h
		edges := []float64{e.x0}
		for _, c := range cuts {
			edges = append(edges, c[0]+pad, c[1]-pad)
		}
		edges = append(edges, e.x1)
		for k := 0; k+1 < len(edges); k += 2 {
			if s, t := edges[k], edges[k+1]; t-s > 0.5*h {
				y0, y1 := float32(e.y0), float32(e.y1)
				out = append(out, quad{{float32(s), y0}, {float32(t), y0}, {float32(t), y1}, {float32(s), y1}})
			}
		}
	}
	return out
}

// ruleColumns are the columns of vertical table rules crossing a line.
func ruleColumns(px func(x, y int) byte, xa, xb int, y0, y1 float64, gw, gh int, thr byte) map[int]bool {
	h := y1 - y0
	band := int(math.Ceil(0.35 * h))
	top, bot := int(y0), int(math.Ceil(y1))
	share := func(x, ya, yb int) float64 {
		ya, yb = min(max(ya, 0), gh), min(max(yb, 0), gh)
		if yb <= ya || x < 0 || x >= gw {
			return 0
		}
		n := 0
		for y := ya; y < yb; y++ {
			if px(x, y) < thr {
				n++
			}
		}
		return float64(n) / float64(yb-ya)
	}
	var solid []bool
	for x := xa; x < xb; x++ {
		solid = append(solid, share(x, top, bot) >= 0.9 && share(x, top-band, top) >= 0.8 && share(x, bot, bot+band) >= 0.8)
	}
	maxW := max(int(math.Ceil(0.15*h)), 3)
	out := map[int]bool{}
	for i := 0; i < len(solid); {
		if !solid[i] {
			i++
			continue
		}
		start := i
		for i < len(solid) && solid[i] {
			i++
		}
		flank := max(int(math.Ceil(0.25*h)), 3)
		blank := func(from, to int) bool {
			n := 0
			for x := from; x < to; x++ {
				if share(x, top, bot) < 0.1 {
					n++
				}
			}
			return n*2 >= to-from
		}
		if rs, re := xa+start, xa+i; i-start <= maxW && blank(rs-flank, rs) && blank(re, re+flank) {
			pad := max(int(math.Ceil(0.06*h)), 2)
			for x := rs - pad; x < re+pad; x++ {
				out[x] = true
			}
		}
	}
	return out
}

func majority(gs []int) int {
	var n [4]int
	for _, g := range gs {
		n[g]++
	}
	best := 0
	for i := 1; i < 4; i++ {
		if n[i] > n[best] {
			best = i
		}
	}
	return best
}

var scriptRanges = [4][][2]rune{
	{{'A', 'Z'}, {'a', 'z'}, {0x00c0, 0x024f}, {0x0370, 0x04ff}},
	{{0x3040, 0x30ff}, {0x3400, 0x9fff}, {0xac00, 0xd7af}, {0xf900, 0xfaff}},
	{{0x0590, 0x08ff}, {0xfb1d, 0xfdff}, {0xfe70, 0xfeff}},
	{{0x0900, 0x0dff}, {0x0e00, 0x0eff}, {0x0f00, 0x109f}, {0x10a0, 0x10ff}, {0x0530, 0x058f}, {0x1200, 0x139f}, {0x1780, 0x17ff}},
}

// scriptChars counts the characters of a group's scripts.
func scriptChars(group int, text string) int {
	n := 0
	for _, c := range text {
		for _, r := range scriptRanges[group] {
			if c >= r[0] && c <= r[1] {
				n++
				break
			}
		}
	}
	return n
}

// Look-alike letters of other scripts, and what they are in Latin.
var homoglyphs = func() map[rune]rune {
	m := map[rune]rune{}
	for _, p := range [][2]string{
		{"аеорсухкіјѕԁԛԝАВЕКМНОРСТХІЈЅΑΒΕΖΗΙΚΜΝΟΡΤΥΧοαν", "aeopcyxkijsdqwABEKMHOPCTXIJSABEZHIKMNOPTYXoav"},
		{"ՍսՕօոհցզաԼՏนทรอบ๐ບນຣ໐၀ဝ", "UuOonhgqwLSunsououusooo"},
	} {
		to := []rune(p[1])
		for i, c := range []rune(p[0]) {
			if i < len(to) {
				if _, ok := m[c]; !ok {
					m[c] = to[i]
				}
			}
		}
	}
	return m
}()

var toCyrillic = func() map[rune]rune {
	m := map[rune]rune{}
	to := []rune("асеорхуіАВСЕНКМОРТХУІАВГЕНКМОПРТХао")
	for i, c := range []rune("aceopxyiABCEHKMOPTXYIΑΒΓΕΗΚΜΟΠΡΤΧαο") {
		if _, ok := m[c]; !ok && i < len(to) {
			m[c] = to[i]
		}
	}
	return m
}()

var digitZeros = []rune{0x0660, 0x06f0, 0x0966, 0x09e6, 0x0a66, 0x0ae6, 0x0b66, 0x0be6, 0x0c66, 0x0ce6, 0x0d66, 0x0de6,
	0x0e50, 0x0ed0, 0x0f20, 0x1040, 0x1090, 0x17e0}

// isAlphabetic is Unicode's Alphabetic property.
func isAlphabetic(c rune) bool {
	return unicode.IsLetter(c) || unicode.In(c, unicode.Nl, unicode.Other_Alphabetic)
}

func isLatinLetter(c rune) bool {
	return c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= 0x00c0 && c <= 0x024f && isAlphabetic(c)
}

func count(s string, f func(rune) bool) int {
	n := 0
	for _, c := range s {
		if f(c) {
			n++
		}
	}
	return n
}

func latinLetters(s string) int { return count(s, isLatinLetter) }

func latinLookalike(c rune, upper bool) (rune, bool) {
	if r, ok := homoglyphs[c]; ok {
		return r, true
	}
	pick := func(u, l rune) (rune, bool) {
		if upper {
			return u, true
		}
		return l, true
	}
	switch c {
	case 'т':
		return pick('T', 't')
	case 'н':
		return pick('H', 'h')
	case 'м':
		return pick('M', 'm')
	case 'п', 'л':
		return 'n', true
	case 'г':
		return 'r', true
	}
	return 0, false
}

func between(lo, hi rune) func(rune) bool { return func(c rune) bool { return c >= lo && c <= hi } }

// cleanLatin folds look-alike letters and digits back into the script the
// word or line is written in.
func cleanLatin(text string) string {
	lat := latinLetters(text)
	other := func(c rune) bool { return isAlphabetic(c) && !isLatinLetter(c) }
	latinLine := lat > 0 && lat >= 2*count(text, other)
	cyrLine := count(text, between(0x0400, 0x04ff)) > lat
	var out strings.Builder
	// every white space character ends a word, and becomes one space
	start, first := 0, true
	runes := []rune(text)
	for i := 0; i <= len(runes); i++ {
		if i < len(runes) && !unicode.IsSpace(runes[i]) {
			continue
		}
		if !first {
			out.WriteByte(' ')
		}
		first = false
		word := string(runes[start:i])
		start = i + 1
		wl, wo := latinLetters(word), count(word, other)
		upper := count(word, unicode.IsUpper) > count(word, unicode.IsLower)
		allLookalike := wo > 0 && count(word, func(c rune) bool {
			if !isAlphabetic(c) || isLatinLetter(c) {
				return false
			}
			_, ok := latinLookalike(c, upper)
			return !ok || c >= 0x0370 && c <= 0x03ff
		}) == 0
		cg := count(word, between(0x0370, 0x04ff))
		foldCG := cg > 0 && wl >= cg
		fold := latinLine && wo > 0 && (wl >= wo || allLookalike)
		cyr := count(word, between(0x0400, 0x04ff))
		lookalikesOnly := count(word, func(c rune) bool {
			_, ok := toCyrillic[c]
			return isAlphabetic(c) && !(c >= 0x0400 && c <= 0x04ff) && !ok
		}) == 0
		toCyr := cyr >= 2 && cyr > wl+(cg-cyr) || cyr >= 1 && cyrLine && lookalikesOnly
		for _, c := range word {
			if toCyr {
				if r, ok := toCyrillic[c]; ok {
					c = r
				}
			} else if fold || foldCG && c >= 0x0370 && c <= 0x04ff {
				if r, ok := latinLookalike(c, upper); ok {
					c = r
				}
			}
			for _, z := range digitZeros {
				if latinLine && c >= z && c < z+10 {
					c = '0' + c - z
					break
				}
			}
			out.WriteRune(c)
		}
	}
	return out.String()
}

func isAlnum(c rune) bool { return isAlphabetic(c) || unicode.IsNumber(c) }

func isShortToken(text string) bool {
	t := strings.TrimSpace(text)
	return t != "" && len([]rune(t)) <= 6 && !strings.ContainsFunc(t, unicode.IsSpace) && strings.ContainsFunc(t, isAlnum)
}

// rowBox is the box to read a small detection again in: the height of the
// level line whose row it sits in.
func rowBox(q quad, boxes []quad, m *img) (quad, bool) {
	const pad = float32(0.35)
	x0, y0, x1, y1 := bounds(q)
	cy := (y0 + y1) / 2
	found := false
	var ry0, ry1, near float32
	for _, b := range boxes {
		if b == q || !(abs32(b[1][1]-b[0][1]) <= float32(0.1*(b[1][0]-b[0][0]))) {
			continue
		}
		a0, a1, a2, a3 := bounds(b)
		h := a3 - a1
		if !(a2-a0 >= 2*h && cy >= a1+float32(0.25*h) && cy <= a3-float32(0.25*h)) {
			continue
		}
		if d := abs32(a1 + a3 - float32(2*cy)); !found || d < near {
			found, near, ry0, ry1 = true, d, a1, a3
		}
	}
	h := ry1 - ry0
	if !found || x1-x0 > 2*h {
		return quad{}, false
	}
	cx := (x0 + x1) / 2
	half := max((x1-x0)/2, float32(0.3*h)) + float32(pad*h)
	bx0, bx1 := max(cx-half, 0), min(cx+half, float32(m.w))
	by0, by1 := max(ry0, 0), min(ry1, float32(m.h))
	return quad{{bx0, by0}, {bx1, by0}, {bx1, by1}, {bx0, by1}}, true
}

// inGutter reports whether text sits close on both sides of a box.
func inGutter(q quad, boxes []quad) bool {
	x0, y0, x1, y1 := bounds(q)
	cy := (y0 + y1) / 2
	left, right := false, false
	for _, b := range boxes {
		if b == q {
			continue
		}
		a0, a1, a2, a3 := bounds(b)
		h := a3 - a1
		if a2-a0 < 2*h || cy < a1-float32(2.5*h) || cy > a3+float32(2.5*h) {
			continue
		}
		left = left || a2 <= x0+float32(0.5*h) && x0-a2 < h
		right = right || a0 >= x1-float32(0.5*h) && a0-x1 < h
	}
	return left && right
}

const symbolConf = float32(0.75)

func isTableSymbol(text string, conf float32) bool {
	t := []rune(strings.TrimSpace(text))
	return conf >= symbolConf && len(t) >= 1 && len(t) <= 3 &&
		!slices.ContainsFunc(t, func(c rune) bool { return !strings.ContainsRune("-\u2013\u2014?*%#+=/~", c) })
}

func isJunk(text string, conf float32) bool {
	n := count(text, isAlnum)
	return n == 0 || n <= 2 && conf < 0.8
}
