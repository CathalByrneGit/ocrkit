package myna

import (
	"image"
	"regexp"
	"slices"
	"strings"
	"unicode"
)

// page is an upright page laid out.
type page struct {
	width, height int
	segs          []segment
	blocks        []block // in reading order
}

var (
	urlTail    = regexp.MustCompile(`(?:https?://|www\.)\S*$`)
	urlGoesOn  = regexp.MustCompile(`^[A-Za-z0-9/._%~#?=&+-]+(?:[\s\p{Z}]|$)`)
	lineHyphen = regexp.MustCompile(`([\p{L}\p{Nl}\p{No}]*)[-\x{ad}]$`)
	ownMarker  = regexp.MustCompile(`(?i)^\s*(\(?\p{Nd}{1,3}[.)]|\(?[a-zA-Z][.)]|\(?(?:i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)[.)])\s+\S`)
	junkHan    = regexp.MustCompile(`(?:[\x{3400}-\x{9fff}][ \x{3000}]*){8,}`)
	hanKana    = regexp.MustCompile(`[\x{3040}-\x{30ff}\x{3400}-\x{9fff}\x{f900}-\x{faff}\x{20000}-\x{2fa1f}]`)
	spaces     = regexp.MustCompile(`[\s\p{Z}]{2,}`)
)

// compoundHyphen reports that a hyphen at a's end belongs to the word b goes
// on with: after a single letter, digits or an acronym, or before a capital.
// Otherwise the word was broken at the line's end.
func compoundHyphen(a, b string) bool {
	m := lineHyphen.FindStringSubmatch(a)
	first := []rune(b)
	if m == nil || len(first) == 0 || !unicode.IsLetter(first[0]) {
		return false
	}
	x := []rune(m[1])
	return len(x) <= 1 || !slices.ContainsFunc(x, func(r rune) bool { return !unicode.IsUpper(r) }) || unicode.IsUpper(first[0])
}

// blockText is the text of a block's segments, joined line by line.
func (p *page) blockText(ids []int) string {
	out, prev := "", -1<<62
	for _, i := range ids {
		s := p.segs[i]
		t := strings.TrimSpace(s.text)
		if t == "" {
			continue
		}
		r, first := []rune(out), []rune(t)[0]
		n := len(r)
		next := s.line != prev
		switch {
		case out == "":
			out = t
		case next && r[n-1] == '\u00ad':
			if compoundHyphen(out, t) {
				out = string(r[:n-1]) + "-" + t
			} else {
				out = string(r[:n-1]) + t
			}
		case next && urlTail.MatchString(out) && !strings.ContainsRune(".,;)", r[n-1]) && urlGoesOn.MatchString(t):
			out += t
		case next && r[n-1] == '-' && n > 1 && (unicode.IsLetter(r[n-2]) || isDigitRune(r[n-2])) &&
			(unicode.IsLower(first) || isDigitRune(r[n-2]) && (unicode.IsLetter(first) || unicode.IsNumber(first))):
			if compoundHyphen(out, t) {
				out += t
			} else {
				out = string(r[:n-1]) + t
			}
		default:
			out += " " + t
		}
		prev = s.line
	}
	return strings.ReplaceAll(out, "\u00ad", "-")
}

// acrossBlocks rejoins a word hyphenated where one text block ends and the
// next begins; it returns the texts it changed.
func (p *page) acrossBlocks() map[int]string {
	texts := map[int]string{}
	of := func(k int) string {
		if t, ok := texts[k]; ok {
			return t
		}
		return p.blockText(p.blocks[k].segs)
	}
	word := regexp.MustCompile(`^[\p{L}\p{Nl}\p{No}]+`)
	for i := 0; i+1 < len(p.blocks); i++ {
		if p.blocks[i].label != "text" || p.blocks[i+1].label != "text" {
			continue
		}
		a, b := of(i), of(i+1)
		r, f := []rune(a), []rune(b)
		n := len(r)
		if n < 2 || len(f) == 0 || r[n-1] != '-' || !unicode.IsLetter(r[n-2]) || !unicode.IsLower(f[0]) {
			continue
		}
		m := word.FindString(b)
		if compoundHyphen(a, b) {
			texts[i] = a + m
		} else {
			texts[i] = string(r[:n-1]) + m
		}
		texts[i+1] = strings.TrimLeftFunc(b[len(m):], unicode.IsSpace)
	}
	return texts
}

// text is a block's text as it is written out.
func (p *page) text(b block) string { return p.blockText(b.segs) }

// headingLevels numbers headings 1 to 3 by size, when they come in two or
// more sizes.
func (p *page) headingLevels() map[int]int {
	size := map[int]float64{}
	for k, b := range p.blocks {
		if b.label != "heading" {
			continue
		}
		var v []float64
		for _, i := range b.segs {
			if p.segs[i].size != 0 {
				v = append(v, p.segs[i].size)
			}
		}
		if len(v) > 0 {
			slices.Sort(v)
			size[k] = v[len(v)/2]
		}
	}
	if len(size) < 2 {
		return nil
	}
	var all []float64
	for _, v := range size {
		all = append(all, v)
	}
	slices.Sort(all)
	slices.Reverse(all)
	all = slices.Compact(all)
	rank := map[float64]int{}
	group, last := 0, all[0]
	for _, v := range all {
		if v < 0.92*last {
			group++
		}
		last = v
		rank[v] = min(group, 2)
	}
	if group == 0 {
		return nil
	}
	out := map[int]int{}
	for k, v := range size {
		out[k] = 1 + rank[v]
	}
	return out
}

var (
	escapeHTML = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&#x27;")
	ligatures  = strings.NewReplacer("ﬀ", "ff", "ﬁ", "fi", "ﬂ", "fl", "ﬃ", "ffi", "ﬄ", "ffl", "ﬅ", "ft", "ﬆ", "st")
)

// dropJunkHan removes a long run of one Han character, a texture read as text.
func dropJunkHan(s string) string {
	return junkHan.ReplaceAllStringFunc(s, func(m string) string {
		count := map[rune]int{}
		n, top := 0, 0
		for _, r := range m {
			if r >= 0x3400 && r <= 0x9fff {
				n++
				count[r]++
				top = max(top, count[r])
			}
		}
		if float64(top) >= 0.5*float64(n) {
			return ""
		}
		return m
	})
}

// joinCJK drops the spaces between two Han or kana characters.
func joinCJK(s string) string {
	r := []rune(s)
	cjk := func(c rune) bool {
		return c >= 0x3040 && c <= 0x30ff || c >= 0x3400 && c <= 0x9fff || c >= 0xf900 && c <= 0xfaff
	}
	var out []rune
	for i := 0; i < len(r); i++ {
		j := i
		for j < len(r) && (r[j] == ' ' || r[j] == '\u3000') {
			j++
		}
		if j > i && i > 0 && cjk(r[i-1]) && j < len(r) && cjk(r[j]) {
			i = j - 1
			continue
		}
		out = append(out, r[i])
	}
	return string(out)
}

// html is the page as myna-ocr writes it.
func (p *page) html() string {
	var parts []string
	list := false
	closeList := func() {
		if list {
			parts = append(parts, "</ul>")
			list = false
		}
	}
	over, levels := p.acrossBlocks(), p.headingLevels()
	for k, b := range p.blocks {
		if b.label == "list" {
			t := p.blockText(b.segs)
			if ownMarker.MatchString(t) {
				closeList()
				parts = append(parts, "<p>"+escapeHTML.Replace(t)+"</p>")
				continue
			}
			if !list {
				parts = append(parts, "<ul>")
				list = true
			}
			parts = append(parts, "<li>"+escapeHTML.Replace(t)+"</li>")
			continue
		}
		closeList()
		if b.label == "table" && b.html != "" {
			parts = append(parts, b.html)
			continue
		}
		t, ok := over[k]
		if !ok {
			t = p.blockText(b.segs)
		}
		if t == "" {
			continue
		}
		t = escapeHTML.Replace(t)
		switch b.label {
		case "heading":
			n := levels[k]
			if n == 0 {
				n = 2
			}
			parts = append(parts, "<h"+itoa(n)+">"+t+"</h"+itoa(n)+">")
		case "code":
			parts = append(parts, "<pre>"+t+"</pre>")
		default:
			parts = append(parts, "<p>"+t+"</p>")
		}
	}
	closeList()
	return joinCJK(dropJunkHan(ligatures.Replace(strings.Join(parts, "\n"))))
}

// strayHan reports a page with a few Han or kana characters among much other
// text, some read by OCR: misreads of logos and cells.
func strayHan(segs []segment) bool {
	han, letters := 0, 0
	for _, s := range segs {
		han += len(hanKana.FindAllString(s.text, -1))
		for _, r := range s.text {
			if unicode.IsLetter(r) {
				letters++
			}
		}
	}
	return han > 0 && letters >= 200 && float64(han) < 0.03*float64(letters)
}

func dropStrayHan(segs []segment) []segment {
	var out []segment
	for _, s := range segs {
		if !hanKana.MatchString(s.text) {
			out = append(out, s)
			continue
		}
		t := strings.TrimSpace(spaces.ReplaceAllString(hanKana.ReplaceAllString(s.text, ""), " "))
		if t == "" {
			continue
		}
		var words []word
		for _, w := range s.words {
			if v := hanKana.ReplaceAllString(w.text, ""); v != "" {
				words = append(words, word{w.box, v})
			}
		}
		s.text, s.words = t, words
		out = append(out, s)
	}
	return out
}

// page lays out an upright page's segments.
func (l *layoutModel) page(g *image.Gray, segs []segment, after func([]segment, []block) error) (*page, error) {
	stray := strayHan(segs)
	if stray {
		segs = dropStrayHan(segs)
	}
	blocks, err := l.blocks(g, segs)
	if err != nil {
		return nil, err
	}
	if after != nil {
		if err := after(segs, blocks); err != nil {
			return nil, err
		}
	}
	if stray || !slices.ContainsFunc(segs, func(s segment) bool { return hanKana.MatchString(s.text) }) {
		for i := range blocks {
			blocks[i].html = hanKana.ReplaceAllString(blocks[i].html, "")
		}
	}
	p := &page{width: g.Rect.Dx(), height: g.Rect.Dy(), segs: segs}
	p.blocks = l.orderBlocks(blocks, segs, p.width, p.height)
	return p, nil
}
