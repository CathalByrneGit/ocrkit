package myna

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// Lines are read by one recogniser per script group: L (Latin, Cyrillic,
// Greek), C (Chinese, Japanese, Korean) and W (the rest, shared between four
// experts), with a Korean expert for C and a handwriting reader for L lines
// read with doubt.
const (
	groupL, groupC, groupW = 0, 1, 2

	routerWidth = 320
	routerBatch = 32
	sure        = 0.9
	expertSure  = 0.95
	nativeWant  = 2
	lazySure    = 0.8
	handConf    = 0.995
	rescueConf  = 0.95
	wPage       = 0.3
	wProb       = 0.01
	cjkPage     = 0.15
	tallPage    = 0.3
	koreanMin   = 4
	hiHeight    = 48

	garbageShare = 0.45
	garbageConf  = 0.85
	garbageGain  = 0.05
	handTwin     = 5.2
)

var wTags = [4]string{"wina", "winb", "woth", "wsea"}

// wScripts are the code points each W expert reads.
var wScripts = map[string][][2]rune{
	"wsea": {{0x0e00, 0x0eff}, {0x1780, 0x17ff}, {0x19e0, 0x19ff}, {0x1000, 0x109f}, {0xa9e0, 0xa9ff}, {0xaa60, 0xaa7f}},
	"wina": {{0x0900, 0x0b7f}, {0xa8e0, 0xa8ff}},
	"winb": {{0x0b80, 0x0dff}},
	"woth": {{0x0590, 0x05ff}, {0xfb1d, 0xfb4f}, {0x0600, 0x06ff}, {0x0750, 0x077f}, {0x08a0, 0x08ff}, {0xfb50, 0xfdff},
		{0xfe70, 0xfeff}, {0x1200, 0x139f}, {0x2d80, 0x2ddf}, {0xab00, 0xab2f}, {0x0530, 0x058f}, {0x10a0, 0x10ff},
		{0x2d00, 0x2d2f}, {0x1c90, 0x1cbf}},
}

var hangul = [][2]rune{{0xac00, 0xd7af}, {0x1100, 0x11ff}, {0x3130, 0x318f}, {0xa960, 0xa97f}, {0xd7b0, 0xd7ff}}

func within(r rune, ranges [][2]rune) bool {
	return slices.ContainsFunc(ranges, func(a [2]rune) bool { return r >= a[0] && r <= a[1] })
}

func count(s string, ok func(rune) bool) (n int) {
	for _, r := range s {
		if ok(r) {
			n++
		}
	}
	return n
}

// strips is a line's crops: as the router and the 32-row recognisers see it,
// and, cut when asked for, at 48 rows and as a taller band.
type strips struct {
	crop     cv.Plane
	hi, tall func() cv.Plane
}

type routed struct {
	router, router6          *onnx.Model
	latin, cjk, korean, hand *reader
	experts                  map[string]*reader
	variants                 map[rune]string
	simplified, traditional  map[rune]bool
}

func openRouted(dir string) (*routed, error) {
	r := &routed{experts: map[string]*reader{}}
	var err error
	if r.router, err = onnx.LoadFile(filepath.Join(dir, "router.onnx")); err != nil {
		return nil, err
	}
	if r.router6, err = onnx.LoadFile(filepath.Join(dir, "router6.onnx")); err != nil {
		return nil, err
	}
	for _, m := range []struct {
		to     **reader
		suffix string
	}{{&r.latin, ""}, {&r.cjk, "_C"}, {&r.korean, "_C_k"}, {&r.hand, "_H"}} {
		if *m.to, err = openReader(dir, "rec_topk"+m.suffix, "meta"+m.suffix); err != nil {
			return nil, err
		}
	}
	for _, tag := range wTags {
		if r.experts[tag], err = openReader(dir, "rec_topk_W_"+tag, "meta_W_"+tag); err != nil {
			return nil, err
		}
	}
	if err := r.loadLexicons(dir); err != nil {
		return nil, err
	}
	lm, err := openCharLM(dir)
	if err != nil {
		return nil, err
	}
	r.cjk.lm, r.korean.lm = lm, lm
	return r, r.loadVariants(filepath.Join(dir, "variant_map.json"))
}

// loadLexicons gives the L and handwriting readers the Latin word list and
// each W expert the list of its scripts.
func (r *routed) loadLexicons(dir string) error {
	latin, err := openWords(dir, "lexicon_L.lx", true)
	if err != nil {
		return err
	}
	others, err := openWords(dir, "lexicon_W", false)
	if err != nil {
		return err
	}
	r.latin.lex = newLexicon(latin, true, r.latin.chars)
	r.hand.lex = newLexicon(latin, true, r.hand.chars)
	r.hand.lex.twin = handTwin
	for _, e := range r.experts {
		e.lex = newLexicon(others, false, e.chars)
	}
	return nil
}

// recheck reads again, with the best other group, L lines that came out as
// mostly unknown words: a page of another script routed to L reads so.
func (c *call) recheck() error {
	vocab := c.r.latin.lex.words
	bad := c.where(func(k int) bool {
		if c.top[k] != groupL || c.out[k].conf >= garbageConf {
			return false
		}
		words, _ := wordsOf([]rune(c.out[k].text), latinLetter)
		n, unknown := 0, 0
		for _, w := range words {
			if len([]rune(w)) >= 3 {
				n++
				if !vocab.has(strings.ToLower(w)) {
					unknown++
				}
			}
		}
		return n >= 3 && float64(unknown)/float64(n) >= garbageShare
	})
	for _, g := range []int{groupW, groupC} {
		var idx []int
		for _, k := range bad {
			if c.other[k] == g {
				idx = append(idx, k)
			}
		}
		letter := func(r rune) bool { return unicode.IsLetter(r) && r >= 0x530 }
		if err := c.reread(g, idx, func(k int, got reading) {
			if got.conf >= c.out[k].conf+garbageGain && count(got.text, letter) > 0 {
				c.out[k], c.src[k] = got, groupNames[g]
			}
		}); err != nil {
			return err
		}
	}
	return nil
}

// softmaxRows turns a router's logits into probabilities.
func softmaxRows(v []float32, n int) [][]float64 {
	k := len(v) / max(n, 1)
	out := make([][]float64, n)
	for i := range out {
		row := v[i*k : (i+1)*k]
		top := slices.Max(row)
		p := make([]float64, k)
		sum := float32(0)
		e := make([]float32, k)
		for j, x := range row {
			e[j] = float32(math.Exp(float64(x - top)))
			sum += e[j]
		}
		for j := range p {
			p[j] = float64(e[j] / sum)
		}
		out[i] = p
	}
	return out
}

// probs runs a router on each line's first columns; a wide line is judged on
// its middle too, and the two averaged.
func probs(m *onnx.Model, lines []strips) ([][]float64, error) {
	type window struct {
		line, from, to int
	}
	var wins []window
	for i, l := range lines {
		w := l.crop.W
		wins = append(wins, window{i, 0, min(w, routerWidth)})
		if w > routerWidth*3/2 {
			from := max(0, w/2-routerWidth/2)
			wins = append(wins, window{i, from, min(w, w/2-routerWidth/2+routerWidth)})
		}
	}
	out := make([][]float64, len(lines))
	seen := make([]int, len(lines))
	for part := range slices.Chunk(wins, routerBatch) {
		widest := 0
		for _, win := range part {
			widest = max(widest, win.to-win.from)
		}
		w := max(8, (widest+7)/8*8)
		x := make([]float32, len(part)*cropHeight*w)
		widths := make([]int64, len(part))
		for i, win := range part {
			c := lines[win.line].crop
			widths[i] = int64(win.to - win.from)
			for y := range cropHeight {
				copy(x[(i*cropHeight+y)*w:], c.Pix[y*c.W+win.from:y*c.W+win.to])
			}
		}
		res, err := m.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, len(part), 1, cropHeight, w), "widths": onnx.FromInts(widths, len(part))})
		if err != nil {
			return nil, err
		}
		for i, p := range softmaxRows(res[m.Outputs[0].Name].AsFloat(), len(part)) {
			l := part[i].line
			if out[l] == nil {
				out[l] = make([]float64, len(p))
			}
			for j, v := range p {
				out[l][j] += v
			}
			seen[l]++
		}
	}
	for i := range out {
		for j := range out[i] {
			out[i][j] /= float64(seen[i])
		}
	}
	return out, nil
}

// call is one set of lines being read: their routing and readings so far.
type call struct {
	r        *routed
	lines    []strips
	p3, p6   [][]float64
	q        [][3]float64 // each line's probabilities combined with the page's
	top      []int
	runnerUp []int // -1 when the line's group is sure
	other    []int // the best group other than L, or the third
	tallOK   bool
	out      []reading
	src      []string
	alt      []string
	altXS    [][]float64
}

// route weighs each line's router probabilities by the whole page's.
func (c *call) route() {
	var page [3]float64
	total := 0.0
	for i, p := range c.p3 {
		w := float64(min(c.lines[i].crop.W, routerWidth))
		for g := range page {
			page[g] += min(max(p[g], 1e-6), 1) * w
		}
		total += w
	}
	for g := range page {
		page[g] = min(max(page[g]/max(total, 1), 1e-6), 1)
	}
	words := 0
	for i, p := range c.p3 {
		var s [3]float64
		for g := range s {
			s[g] = math.Log(min(max(p[g], 1e-6), 1)) + math.Log(page[g])
		}
		best := max(s[0], s[1], s[2])
		sum := 0.0
		for g := range s {
			s[g] = math.Exp(s[g] - best)
			sum += s[g]
		}
		for g := range s {
			s[g] /= sum
		}
		c.q[i] = s
		order := []int{0, 1, 2}
		slices.SortStableFunc(order, func(a, b int) int {
			switch {
			case s[a] > s[b]:
				return -1
			case s[a] < s[b]:
				return 1
			}
			return 0
		})
		c.top[i] = order[0]
		c.runnerUp[i] = order[1]
		c.other[i] = order[1]
		if order[1] == groupL {
			c.other[i] = order[2]
		}
		if s[order[0]] >= sure {
			c.runnerUp[i] = -1
		}
		if order[0] == groupW {
			words++
		}
	}
	c.tallOK = len(c.top) > 0 && float64(words)/float64(len(c.top)) >= tallPage
}

// with reads the lines idx on the crops pick gives, the positions brought
// back to the columns of the 32-row crop.
func (c *call) with(r *reader, idx []int, pick func(strips) cv.Plane) ([]reading, error) {
	crops := make([]cv.Plane, len(idx))
	for i, k := range idx {
		crops[i] = pick(c.lines[k])
	}
	out, err := r.read(crops)
	if err != nil {
		return nil, err
	}
	for i, k := range idx {
		f := float64(c.lines[k].crop.W) / float64(max(crops[i].W, 1))
		for j := range out[i].xs {
			out[i].xs[j] *= f
		}
	}
	return out, nil
}

func flat(s strips) cv.Plane { return s.crop }
func high(s strips) cv.Plane { return s.hi() }

func (c *call) expert(tag string, idx []int) ([]reading, error) {
	pick := high
	if c.tallOK && (tag == "wsea" || tag == "winb") {
		pick = func(s strips) cv.Plane { return s.tall() }
	}
	return c.with(c.r.experts[tag], idx, pick)
}

// each reads the lines of idx for which expert number e was chosen.
func (c *call) each(idx []int, choose func(j int) int, keep func(j int, r reading)) error {
	for e, tag := range wTags {
		var js, sel []int
		for j, k := range idx {
			if choose(j) == e {
				js, sel = append(js, j), append(sel, k)
			}
		}
		if len(sel) == 0 {
			continue
		}
		got, err := c.expert(tag, sel)
		if err != nil {
			return err
		}
		for i, j := range js {
			keep(j, got[i])
		}
	}
	return nil
}

// read reads the lines idx with group g.
func (c *call) read(g int, idx []int) ([]reading, error) {
	switch g {
	case groupL:
		return c.with(c.r.latin, idx, flat)
	case groupC:
		return c.with(c.r.cjk, idx, high)
	}
	// The W group has no model of its own: router6 picks each line's expert.
	order := make([][4]int, len(idx))
	share := make([]float64, len(idx))
	for j, k := range idx {
		p := c.p6[k][2:6]
		o := [4]int{0, 1, 2, 3}
		slices.SortStableFunc(o[:], func(a, b int) int {
			switch {
			case p[a] > p[b]:
				return -1
			case p[a] < p[b]:
				return 1
			}
			return 0
		})
		order[j] = o
		share[j] = p[o[0]] / max(p[0]+p[1]+p[2]+p[3], 1e-9)
	}
	out := make([]reading, len(idx))
	if err := c.each(idx, func(j int) int { return order[j][0] }, func(j int, r reading) { out[j] = r }); err != nil {
		return nil, err
	}
	// A line W was only the runner-up for counts when the expert finds its
	// own script in it.
	fallback := func(k int) bool { return c.p3[k][groupW] < 0.5 && c.top[k] != groupW }
	for j, k := range idx {
		if !fallback(k) {
			continue
		}
		script := wScripts[wTags[order[j][0]]]
		if out[j].text == "" || count(out[j].text, func(r rune) bool { return within(r, script) }) < nativeWant {
			out[j].conf = 0
		}
	}
	// Unsure between experts: the runner-up expert reads it too.
	err := c.each(idx, func(j int) int {
		if share[j] < expertSure && !fallback(idx[j]) {
			return order[j][1]
		}
		return -1
	}, func(j int, r reading) {
		if r.text != "" && r.conf > out[j].conf {
			out[j] = r
		}
	})
	return out, err
}

// reread reads lines with another group and lets keep decide what stays.
func (c *call) reread(g int, idx []int, keep func(k int, r reading)) error {
	if len(idx) == 0 {
		return nil
	}
	got, err := c.read(g, idx)
	if err != nil {
		return err
	}
	for i, k := range idx {
		keep(k, got[i])
	}
	return nil
}

func (c *call) where(ok func(k int) bool) (out []int) {
	for k := range c.lines {
		if ok(k) {
			out = append(out, k)
		}
	}
	return out
}

func (c *call) share(g int) float64 {
	n := 0
	for _, t := range c.top {
		if t == g {
			n++
		}
	}
	return float64(n) / float64(max(len(c.top), 1))
}

var groupNames = [3]string{"L", "C", "W"}

// koreanPass gives lines the C reader found Hangul in to the Korean expert.
// onKorean limits it to a page that is mostly Korean.
func (c *call) koreanPass(only []int, onKorean bool) error {
	mine := c.where(func(k int) bool { return c.src[k] == "C" })
	if len(mine) == 0 || only != nil && !slices.ContainsFunc(mine, func(k int) bool { return slices.Contains(only, k) }) {
		return nil
	}
	isKorean := func(r rune) bool { return within(r, hangul) }
	anywhere := slices.ContainsFunc(mine, func(k int) bool { return count(c.out[k].text, isKorean) > 0 })
	korean, letters := 0, 0
	for _, o := range c.out {
		korean += count(o.text, isKorean)
		letters += count(o.text, unicode.IsLetter)
	}
	page := korean >= 20 && float64(korean) >= 0.3*float64(max(1, letters))
	if onKorean && !page {
		return nil
	}
	var want []int
	for _, k := range mine {
		if only != nil && !slices.Contains(only, k) {
			continue
		}
		n := count(c.out[k].text, isKorean)
		ok := n >= koreanMin || n >= 2 || page && n >= 1
		// a line without any letter goes with the rest of the page
		if n == 0 {
			ok = anywhere && count(c.out[k].text, unicode.IsLetter) == 0
		}
		if ok {
			want = append(want, k)
		}
	}
	if len(want) == 0 {
		return nil
	}
	got, err := c.with(c.r.korean, want, high)
	if err != nil {
		return err
	}
	for i, k := range want {
		if got[i].text != "" && got[i].conf >= c.out[k].conf-1 {
			c.out[k] = got[i]
		}
	}
	return nil
}

func isCJK(r rune) bool {
	return r >= 0x3040 && r <= 0x30ff || r >= 0x3400 && r <= 0x9fff || r >= 0xac00 && r <= 0xd7af
}

// accents are a text's non-ASCII letters.
func accents(s string) string {
	var out []rune
	for _, r := range s {
		if r > 127 && unicode.IsLetter(r) {
			out = append(out, r)
		}
	}
	slices.Sort(out)
	return string(out)
}

// read reads one page's lines: each group's recogniser, then the second looks.
func (r *routed) read(lines []strips) (*call, error) {
	n := len(lines)
	c := &call{r: r, lines: lines, q: make([][3]float64, n), top: make([]int, n), runnerUp: make([]int, n), other: make([]int, n),
		out: make([]reading, n), src: make([]string, n), alt: make([]string, n), altXS: make([][]float64, n)}
	if n == 0 {
		return c, nil
	}
	var err error
	if c.p6, err = probs(r.router6, lines); err != nil {
		return nil, err
	}
	if c.p3, err = probs(r.router, lines); err != nil {
		return nil, err
	}
	c.route()
	for g := range groupNames {
		if err := c.reread(g, c.where(func(k int) bool { return c.top[k] == g }), func(k int, got reading) {
			c.out[k], c.src[k] = got, groupNames[g]
		}); err != nil {
			return nil, err
		}
	}
	// unsure lines: the runner-up group's reading, if more confident
	for g := range groupNames {
		if err := c.reread(g, c.where(func(k int) bool { return c.runnerUp[k] == g }), func(k int, got reading) {
			if got.conf > c.out[k].conf {
				c.out[k], c.src[k] = got, groupNames[g]
			}
		}); err != nil {
			return nil, err
		}
	}
	if err := c.recheck(); err != nil {
		return nil, err
	}
	// doubtful L lines of a page that is largely another script
	if c.share(groupW) >= wPage {
		idx := c.where(func(k int) bool { return c.src[k] == "L" && c.out[k].conf < rescueConf && c.q[k][groupW] >= wProb })
		if err := c.reread(groupW, idx, func(k int, got reading) {
			letter := func(r rune) bool { return unicode.IsLetter(r) && r >= 0x530 && r < 0x2000 }
			if count(got.text, letter) > 0 && got.conf >= c.out[k].conf {
				c.out[k], c.src[k] = got, "W"
			}
		}); err != nil {
			return nil, err
		}
	}
	if err := c.koreanPass(nil, false); err != nil {
		return nil, err
	}
	var rescued []int
	if c.share(groupC) >= cjkPage {
		idx := c.where(func(k int) bool { return c.src[k] == "L" && c.out[k].conf < rescueConf })
		if err := c.reread(groupC, idx, func(k int, got reading) {
			if count(got.text, isCJK) > 0 && got.conf >= c.out[k].conf {
				c.out[k], c.src[k] = got, "C"
				rescued = append(rescued, k)
			}
		}); err != nil {
			return nil, err
		}
	}
	if len(rescued) > 0 {
		if err := c.koreanPass(rescued, true); err != nil {
			return nil, err
		}
	}
	if err := c.handwriting(); err != nil {
		return nil, err
	}
	c.variants()
	var latinLines []int
	var texts []string
	for k := range c.out {
		if c.src[k] == "L" || c.src[k] == "H" {
			c.out[k].text = fixScripts(digits(c.out[k].text))
			if c.out[k].text != "" {
				latinLines, texts = append(latinLines, k), append(texts, c.out[k].text)
			}
		}
	}
	fixCedillas(texts)
	for i, k := range latinLines {
		c.out[k].text = texts[i]
	}
	return c, nil
}

// handwriting reads doubtful L lines again with the handwriting reader, which
// may not change L's accented letters.
func (c *call) handwriting() error {
	idx := c.where(func(k int) bool {
		return c.src[k] == "L" && c.out[k].conf < handConf &&
			count(c.out[k].text, func(r rune) bool { return unicode.IsLetter(r) || unicode.IsNumber(r) }) >= 2
	})
	if len(idx) == 0 {
		return nil
	}
	got, err := c.with(c.r.hand, idx, flat)
	if err != nil {
		return err
	}
	for i, k := range idx {
		had := accents(c.out[k].text)
		if had != "" && accents(got[i].text) != had {
			continue
		}
		if got[i].conf > c.out[k].conf && c.r.latin.lex.harm(c.out[k].text, got[i].text) <= 0 {
			c.alt[k], c.altXS[k] = c.out[k].text, c.out[k].xs
			c.out[k], c.src[k] = got[i], "H"
		}
	}
	return nil
}

// loadVariants reads the map of Traditional and Japanese forms to Simplified.
func (r *routed) loadVariants(path string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	var v struct {
		ToSC   map[string]string `json:"to_sc"`
		JPToSC map[string]string `json:"jp_to_sc"`
		SCOnly any               `json:"sc_only"`
		TCOnly any               `json:"tc_only"`
	}
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	r.variants, r.simplified, r.traditional = map[rune]string{}, map[rune]bool{}, map[rune]bool{}
	set := func(m map[rune]bool, v any) {
		switch v := v.(type) {
		case string:
			for _, c := range v {
				m[c] = true
			}
		case []any:
			for _, c := range v {
				if s, ok := c.(string); ok {
					m[[]rune(s)[0]] = true
				}
			}
		}
	}
	set(r.simplified, v.SCOnly)
	set(r.traditional, v.TCOnly)
	for _, m := range []map[string]string{v.ToSC, v.JPToSC} {
		for from, to := range m {
			r.variants[[]rune(from)[0]] = to
		}
	}
	for from := range v.JPToSC {
		r.traditional[[]rune(from)[0]] = true
	}
	return nil
}

// variants maps Traditional and Japanese-only forms on a clearly Simplified
// page: there they are misreadings of their Simplified twins.
func (c *call) variants() {
	idx := c.where(func(k int) bool { return c.src[k] == "C" && c.out[k].text != "" })
	var sb strings.Builder
	for _, k := range idx {
		sb.WriteString(c.out[k].text)
	}
	page := sb.String()
	sc := count(page, func(r rune) bool { return c.r.simplified[r] })
	tc := count(page, func(r rune) bool { return c.r.traditional[r] })
	kana := count(page, func(r rune) bool { return r >= 0x3040 && r <= 0x30ff })
	han := count(page, func(r rune) bool { return r >= 0x3400 && r <= 0x9fff })
	if sc < 5 || sc < 4*tc || float64(kana) >= 0.05*float64(max(han, 1)) {
		return
	}
	for _, k := range idx {
		var out strings.Builder
		for _, r := range c.out[k].text {
			if to, ok := c.r.variants[r]; ok {
				out.WriteString(to)
			} else {
				out.WriteRune(r)
			}
		}
		c.out[k].text = out.String()
	}
}

var lookAlike = map[byte]byte{'o': '0', 'O': '0', 'l': '1', 'I': '1'}

// digits puts the digit back for a single look-alike letter between digits,
// as in "2o19".
func digits(s string) string {
	fix := func(tok string) string {
		core := strings.Trim(tok, ".,;:()[]")
		if len([]rune(core)) < 4 || strings.Trim(core, "0123456789oOlI") != "" {
			return tok
		}
		n, at, found := 0, 0, 0
		for i := range len(core) {
			if core[i] >= '0' && core[i] <= '9' {
				n++
			} else {
				at, found = i, found+1
			}
		}
		isDigit := func(i int) bool { return core[i] >= '0' && core[i] <= '9' }
		if n < 3 || found != 1 || at == 0 || at == len(core)-1 || !isDigit(at-1) || !isDigit(at+1) {
			return tok
		}
		return strings.Replace(tok, core, core[:at]+string(lookAlike[core[at]])+core[at+1:], 1)
	}
	var out strings.Builder
	start := -1
	for i, r := range s {
		if unicode.IsSpace(r) {
			if start >= 0 {
				out.WriteString(fix(s[start:i]))
				start = -1
			}
			out.WriteRune(r)
		} else if start < 0 {
			start = i
		}
	}
	if start >= 0 {
		out.WriteString(fix(s[start:]))
	}
	return out.String()
}
