package myna

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"unicode"
)

// Many misread words are a letter or two off a common one. A line with a word
// the lists do not have is scored again from the recogniser's best classes,
// searching only words that are in the list.
const (
	lexMargin = 4.0  // a word must score at least the reading less this
	beamWidth = 12   // prefixes kept per frame
	maxEdits  = 2    // how far a word may be from the reading
	keepSure  = 0.9  // a word read at least this surely is kept
	pruneLog  = -9.0 // letters below this never extend a prefix
	codeMarks = "._/\\@#(<[{=0123456789"
	minScore  = -1e9
)

// wordList is a byte-sorted word list, front-coded in blocks: each entry is
// the length it shares with the word before and the rest.
type wordList struct {
	fc     []byte
	blocks []int  // where each block starts
	common []byte // per word, whether it may be proposed; nil means every word
	size   int    // words per block
}

// openWords loads <name>.words.fc16.npz, with the common words' flags for a
// Latin list.
func openWords(dir, name string, latin bool) (*wordList, error) {
	path := filepath.Join(dir, name+".words.fc16.npz")
	z, err := loadNPZ(path)
	if err != nil {
		return nil, err
	}
	fc, boff, b := z["fc"], z["boff"], z["B"]
	if fc.descr != "|u1" || boff.descr != "<i4" || b.descr != "<i4" || len(b.data) < 4 || len(boff.data) < 8 {
		return nil, fmt.Errorf("myna: %s: not a word list", path)
	}
	w := &wordList{fc: fc.data, size: int(binary.LittleEndian.Uint32(b.data))}
	for i := 0; i+4 <= len(boff.data); i += 4 {
		at := int(binary.LittleEndian.Uint32(boff.data[i:]))
		if at > len(w.fc) {
			return nil, fmt.Errorf("myna: %s: not a word list", path)
		}
		w.blocks = append(w.blocks, at)
	}
	if latin {
		flags, err := loadNPY(filepath.Join(dir, name+".common150000.flags.npy"))
		if err != nil {
			return nil, err
		}
		w.common = flags.data
	}
	return w, nil
}

// entry decodes the word at p, given the one before it.
func (w *wordList) entry(p int, word []byte) (int, []byte) {
	shared, n := binary.Uvarint(w.fc[p:])
	p += n
	rest, n := binary.Uvarint(w.fc[p:])
	p += n
	return p + int(rest), append(word[:shared], w.fc[p:p+int(rest)]...)
}

// seek finds the first word not below key, and its index.
func (w *wordList) seek(key []byte) (int, []byte) {
	n := len(w.blocks) - 1
	var head []byte
	block := sort.Search(n, func(i int) bool {
		_, head = w.entry(w.blocks[i], head[:0])
		return bytes.Compare(head, key) > 0
	})
	block = max(block-1, 0)
	word := []byte{}
	i := block * w.size
	for p := w.blocks[block]; p < w.blocks[n]; i++ {
		p, word = w.entry(p, word)
		if bytes.Compare(word, key) >= 0 {
			return i, word
		}
	}
	return -1, nil
}

func (w *wordList) lookup(s string) (in, common bool) {
	i, got := w.seek([]byte(s))
	if i < 0 || string(got) != s {
		return false, false
	}
	return true, w.common == nil || i < len(w.common) && w.common[i] != 0
}

func (w *wordList) has(s string) bool { in, _ := w.lookup(s); return in }

func (w *wordList) hasPrefix(s string) bool {
	i, got := w.seek([]byte(s))
	return i >= 0 && bytes.HasPrefix(got, []byte(s))
}

// lexicon rescoring for one recogniser.
type lexicon struct {
	words  *wordList
	latin  bool // Latin, Cyrillic and Greek words; else Brahmic and others, as drawn
	twin   float64
	chars  []string
	class  map[string]int
	letter []bool   // by class
	low    []string // by class, as the list spells it
}

func newLexicon(words *wordList, latin bool, chars []string) *lexicon {
	l := &lexicon{words: words, latin: latin, chars: chars, class: map[string]int{},
		letter: make([]bool, len(chars)+1), low: make([]string, len(chars)+1)}
	for i, c := range chars {
		if len([]rune(c)) == 1 {
			l.class[c] = i + 1
			l.letter[i+1] = l.isLetter(first(c))
		}
		l.low[i+1] = c
		if latin {
			l.low[i+1] = fold(c)
		}
	}
	return l
}

func fold(s string) string { return strings.ReplaceAll(strings.ToLower(s), "’", "'") }

func latinLetter(r rune) bool {
	return r == '\'' || unicode.IsLetter(r) && (r < 0x250 || r >= 0x370 && r <= 0x52f)
}

var brahmicBlocks = [][2]rune{{0x0900, 0x0dff}, {0x0530, 0x058f}, {0x10a0, 0x10ff}, {0x1200, 0x137f}, {0x0590, 0x05ff}}

func (l *lexicon) isLetter(r rune) bool {
	if l.latin {
		return latinLetter(r)
	}
	return r == 0x200c || r == 0x200d || within(r, brahmicBlocks) && (unicode.IsLetter(r) || unicode.IsMark(r))
}

// wordsOf are the runs of letters in text, and where each starts in runes.
func wordsOf(text []rune, letter func(rune) bool) (words []string, at []int) {
	for i := 0; i < len(text); {
		if !letter(text[i]) {
			i++
			continue
		}
		j := i
		for j < len(text) && letter(text[j]) {
			j++
		}
		words, at = append(words, string(text[i:j])), append(at, i)
		i = j
	}
	return words, at
}

// isUpper reports text with cased letters, all of them capitals.
func isUpper(s string) bool {
	cased := false
	for _, r := range s {
		if unicode.IsLower(r) || unicode.IsTitle(r) {
			return false
		}
		cased = cased || unicode.IsUpper(r)
	}
	return cased
}

// suspicious reports a word, as the recogniser emits it, that the list does
// not have and that looks like a word.
func (l *lexicon) suspicious(w string) bool {
	rs := []rune(w)
	least := 2
	if l.latin {
		least = 3
	}
	if len(rs) < least || slices.ContainsFunc(rs, func(r rune) bool { return !l.isLetter(r) }) {
		return false
	}
	if !l.latin {
		return !l.words.has(w)
	}
	if isUpper(w) && len(rs) <= 5 { // acronyms
		return false
	}
	if slices.ContainsFunc(rs[1:], unicode.IsUpper) && !isUpper(w) { // identifiers
		return false
	}
	return !l.words.has(fold(w))
}

// needs reports a line worth scoring again: a suspicious word with a letter
// read unsurely. confs may be nil when they do not line up with the text.
func (l *lexicon) needs(text string, confs []float64) bool {
	rs := []rune(text)
	aligned := len(confs) == len(rs) && confs != nil
	words, at := wordsOf(rs, l.isLetter)
	for i, w := range words {
		key := w
		if !l.latin { // the list holds words as they are drawn
			if strings.ContainsFunc(w, func(r rune) bool { return r >= 0x590 && r <= 0x5ff }) {
				r := []rune(w)
				slices.Reverse(r)
				key = string(r)
			} else {
				key = toVisual(w)
			}
		}
		if l.suspicious(key) && (!aligned || slices.Min(confs[at[i]:at[i]+len([]rune(w))]) < keepSure) {
			return true
		}
	}
	return false
}

// frames are a line's best classes per frame: the blank's score, then k
// classes and their scores.
type frames struct {
	blank []float32
	value []float32
	class []int64
	k     int
}

func addLog(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	if b-a < -30 {
		return a
	}
	return a + math.Log1p(math.Exp(b-a))
}

// score is a class's log probability at frame t; one outside the best gets a
// floor under the last of them.
func (f frames) score(t, class int) float64 {
	row := f.class[t*f.k : (t+1)*f.k]
	for i := len(row) - 1; i >= 0; i-- {
		if int(row[i]) == class {
			return float64(f.value[t*f.k+i])
		}
	}
	return float64(f.value[(t+1)*f.k-1]) - 1
}

// forward is the CTC log likelihood of labels over frames a to b.
func (f frames) forward(a, b int, labels []int) float64 {
	ext := make([]int, 1, 2*len(labels)+1)
	for _, c := range labels {
		ext = append(ext, c, 0)
	}
	n := len(ext)
	al, nl := make([]float64, n), make([]float64, n)
	for i := range al {
		al[i] = minScore
	}
	al[0] = float64(f.blank[a])
	if n > 1 {
		al[1] = f.score(a, ext[1])
	}
	for t := a + 1; t < b; t++ {
		for s := range n {
			v := al[s]
			if s >= 1 {
				v = addLog(v, al[s-1])
			}
			if s >= 2 && ext[s] != 0 && ext[s] != ext[s-2] {
				v = addLog(v, al[s-2])
			}
			nl[s] = minScore
			if v > minScore {
				p := float64(f.blank[t])
				if ext[s] != 0 {
					p = f.score(t, ext[s])
				}
				nl[s] = v + p
			}
		}
		al, nl = nl, al
	}
	if n > 1 {
		return addLog(al[n-1], al[n-2])
	}
	return al[n-1]
}

type beam struct {
	labels     []int
	text       string // as the list spells it
	blank, end float64
}

// search is a CTC prefix beam search over frames a to b that only follows
// words of the list; it returns the best whole word.
func (l *lexicon) search(f frames, a, b int) (best []int, score float64, ok bool) {
	beams := []beam{{blank: 0, end: minScore}}
	for t := a; t < b; t++ {
		var next []beam
		index := map[string]int{}
		at := func(key string, labels []int, text string) *beam {
			i, seen := index[key]
			if !seen {
				i = len(next)
				index[key] = i
				next = append(next, beam{labels, text, minScore, minScore})
			}
			return &next[i]
		}
		for _, p := range beams {
			key := labelKey(p.labels)
			total := addLog(p.blank, p.end)
			q := at(key, p.labels, p.text)
			q.blank = addLog(q.blank, total+float64(f.blank[t]))
			last := -1
			if len(p.labels) > 0 {
				last = p.labels[len(p.labels)-1]
				q.end = addLog(q.end, p.end+f.score(t, last))
			}
			for i := t * f.k; i < (t+1)*f.k; i++ {
				c, v := int(f.class[i]), float64(f.value[i])
				if c <= 0 || c >= len(l.letter) || v < pruneLog || !l.letter[c] {
					continue
				}
				text := p.text + l.low[c]
				if !l.words.hasPrefix(text) {
					continue
				}
				labels := append(slices.Clip(p.labels), c)
				q := at(key+labelKey([]int{c}), labels, text)
				from := total
				if last == c {
					from = p.blank
				}
				q.end = addLog(q.end, from+v)
			}
		}
		if len(next) > beamWidth {
			slices.SortStableFunc(next, func(x, y beam) int {
				switch a, b := addLog(x.blank, x.end), addLog(y.blank, y.end); {
				case a > b:
					return -1
				case a < b:
					return 1
				}
				return 0
			})
			next = next[:beamWidth]
		}
		beams = next
	}
	for _, p := range beams {
		if _, common := l.words.lookup(p.text); !common {
			continue
		}
		if s := addLog(p.blank, p.end); !ok || s > score {
			best, score, ok = p.labels, s, true
		}
	}
	return best, score, ok
}

func labelKey(labels []int) string {
	var b strings.Builder
	for _, c := range labels {
		b.WriteString(strconv.Itoa(c))
		b.WriteByte(' ')
	}
	return b.String()
}

func editDistance(a, b []rune) int {
	p := make([]int, len(b)+1)
	for i := range p {
		p[i] = i
	}
	q := make([]int, len(b)+1)
	for i, x := range a {
		q[0] = i + 1
		for j, y := range b {
			d := p[j]
			if x != y {
				d++
			}
			q[j+1] = min(p[j+1]+1, q[j]+1, d)
		}
		p, q = q, p
	}
	return p[len(b)]
}

// twins reports two words that differ only by letters alike in cursive.
func twins(a, b string) bool {
	x, y := []rune(a), []rune(b)
	if len(x) != len(y) || len(x) < 5 || slices.ContainsFunc(x[1:], func(r rune) bool { return !unicode.IsLower(r) }) {
		return false
	}
	differ := false
	for i := range x {
		p, q := unicode.ToLower(x[i]), unicode.ToLower(y[i])
		if p == q {
			continue
		}
		differ = true
		if !slices.ContainsFunc([]string{"ec", "nu", "nr", "uv", "ao", "ad", "li", "lt", "hb"}, func(s string) bool {
			return s == string([]rune{p, q}) || s == string([]rune{q, p})
		}) {
			return false
		}
	}
	return differ
}

type emission struct{ class, frame int }

func (l *lexicon) char(c int) string {
	if c > 0 && c <= len(l.chars) {
		return l.chars[c-1]
	}
	return ""
}

// fix scores a line's doubtful words again over its n frames; it returns the
// classes and their frames, and whether any word changed.
func (l *lexicon) fix(f frames, n int) (out []emission, changed bool) {
	var em []emission
	prev := -1
	for t := range n {
		c := int(f.class[t*f.k])
		if c != prev && c != 0 {
			em = append(em, emission{c, t})
		}
		prev = c
	}
	isLetter := func(i int) bool {
		s := l.char(em[i].class)
		return s != "" && !strings.ContainsFunc(s, func(r rune) bool { return !l.isLetter(r) })
	}
	isCode := func(i int) bool {
		s := l.char(em[i].class)
		return len(s) == 1 && strings.Contains(codeMarks, s)
	}
	for i := 0; i < len(em); {
		if !isLetter(i) {
			out = append(out, em[i])
			i++
			continue
		}
		j := i
		var word strings.Builder
		var labels []int
		sure := math.Inf(1)
		for ; j < len(em) && isLetter(j); j++ {
			word.WriteString(l.char(em[j].class))
			labels = append(labels, em[j].class)
			sure = min(sure, math.Exp(float64(f.value[em[j].frame*f.k])))
		}
		w := word.String()
		joined := i > 0 && isCode(i-1) || j < len(em) && isCode(j)
		if l.suspicious(w) && !joined && sure < keepSure {
			a, b := 0, n
			if i > 0 {
				a = em[i-1].frame + 1
			}
			if j < len(em) {
				b = em[j].frame
			}
			if cand, score, ok := l.search(f, a, b); ok {
				orig := f.forward(a, b, labels)
				var cw strings.Builder
				for _, c := range cand {
					cw.WriteString(l.char(c))
				}
				from, to := w, cw.String()
				if l.latin {
					from, to = strings.ToLower(from), strings.ToLower(to)
				}
				close := score >= orig-lexMargin || l.twin != 0 && score >= orig-l.twin && twins(w, cw.String())
				if from != to && close && editDistance([]rune(to), []rune(from)) <= maxEdits {
					lo, hi := float64(em[i].frame), float64(em[j-1].frame)
					for k, c := range cand {
						at := lo
						if len(cand) > 1 {
							at = lo + float64(k)*(hi-lo)/float64(len(cand)-1)
						}
						out = append(out, emission{c, int(math.RoundToEven(at))})
					}
					changed = true
					i = j
					continue
				}
			}
		}
		out = append(out, em[i:j]...)
		i = j
	}
	return out, changed
}

const bullets = "●•○◦▪▫■□◆◇►▸‣⁃∙★☆➢➤✓✔"

// symbols are a text's non-ASCII signs, leaving out quotes, bullets and CJK
// punctuation.
func symbols(s string) string {
	var out []rune
	for _, r := range s {
		if r > 127 && !unicode.IsLetter(r) && !unicode.IsNumber(r) && !unicode.IsSpace(r) && !strings.ContainsRune("’‘“”′″"+bullets, r) &&
			!(r >= 0x3000 && r <= 0x303f || r >= 0xff00 && r <= 0xffef) {
			out = append(out, r)
		}
	}
	slices.Sort(out)
	return string(out)
}

func isNumberToken(s string) bool {
	return s != "" && s[0] >= '0' && s[0] <= '9' && strings.Trim(s, "0123456789.,:/%+-") == ""
}

// known reports a token whose parts of three or more letters are all words.
func (l *lexicon) known(w string) bool {
	total := 0
	for _, part := range strings.FieldsFunc(w, func(r rune) bool { return r == '-' || r == '/' || r == '‐' || r == '–' }) {
		letters := []rune(strings.Map(func(r rune) rune {
			if unicode.IsLetter(r) {
				return r
			}
			return -1
		}, part))
		total += len(letters)
		if len(letters) >= 3 && !l.words.has(strings.ToLower(string(letters))) {
			return false
		}
	}
	return total >= 3
}

// replaced pairs up the words that differ between two readings, as Python's
// difflib aligns them.
func replaced(a, b []string, pair func(x, y string)) {
	bi, bj, n := 0, 0, 0
	run := make([]int, len(b)+1)
	for i := range a {
		for j := len(b) - 1; j >= 0; j-- {
			run[j+1] = 0
			if a[i] == b[j] {
				run[j+1] = run[j] + 1
				k := run[j+1]
				// the longest, then the earliest in a, then in b
				if k > n || k == n && i-k+1 == bi && j-k+1 < bj {
					bi, bj, n = i-k+1, j-k+1, k
				}
			}
		}
	}
	if n == 0 {
		for i := range min(len(a), len(b)) {
			pair(a[i], b[i])
		}
		return
	}
	replaced(a[:bi], b[:bj], pair)
	replaced(a[bi+n:], b[bj+n:], pair)
}

// harm counts the words the handwriting reading would spoil less those it
// would mend: above zero, the printed-text reading is kept.
func (l *lexicon) harm(was, now string) int {
	if s := symbols(was); s != "" && s != symbols(now) {
		return 1
	}
	long := func(w string) bool { return count(w, unicode.IsLetter) >= 3 }
	total := 0
	replaced(strings.Fields(was), strings.Fields(now), func(a, b string) {
		x, y := []rune(a), []rune(b)
		swapped := len(x) == len(y)
		if swapped {
			swapped = false
			for i := range x {
				swapped = swapped || unicode.IsDigit(x[i]) && unicode.IsLetter(y[i])
			}
		}
		switch {
		case isNumberToken(strings.Trim(a, "()[],.;:")) && strings.ContainsFunc(b, unicode.IsLetter):
			total++
		case swapped:
			total++
		case strings.Contains(b, "?") && !strings.Contains(a, "?"):
			total++
		case l.known(a) && long(b) && !l.known(b):
			total++
		case l.known(b) && long(a) && !l.known(a):
			total--
		}
	})
	return total
}
