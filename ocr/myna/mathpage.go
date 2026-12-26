package myna

import (
	"encoding/binary"
	"fmt"
	"image"
	"math"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"unicode"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// Setting formulas into a page: displayed ones replace the lines they cover
// before layout; inline ones replace words of text lines after it.
const (
	mathThreshold   = 0.20
	inlineThreshold = 0.40
	mathSure        = 0.70
	inlineSure      = 0.80
	mathMargin      = 0.15
	proposeCues     = 6
	proposeMost     = 30
	inlineCues      = 3
	inlineLexConf   = 0.90
)

const (
	mathCueSet = "=≤≥±×÷∑∫√∞∂≈≠−αβγδεθλμπσφωΔΣΩ"
	allCueSet  = mathCueSet + "+^√∫∑"
)

var structured = regexp.MustCompile(`[\^_]|\\(frac|dfrac|sqrt|sum|int|prod|lim|partial|infty|nabla|cdot|times|leq?|geq?|neq|approx|pm|mp|in|notin|subset|subseteq|cup|cap|` +
	`rightarrow|to|mapsto|equiv|sim|propto|mathbb|mathcal|hat|bar|vec|tilde|dot|overline|` +
	`alpha|beta|gamma|delta|epsilon|varepsilon|zeta|eta|theta|vartheta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|` +
	`upsilon|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)(?:$|[^A-Za-z])`)

// inlineGate is a small learned test of whether an inline read is kept.
type inlineGate struct {
	w, mu, sd    []float64
	b, threshold float64
}

func openGate(dir string) (*inlineGate, error) {
	a, err := loadNPZ(filepath.Join(dir, "inl_gate.npz"))
	if err != nil {
		return nil, err
	}
	g := &inlineGate{}
	var b, thr []float64
	for name, to := range map[string]*[]float64{"w": &g.w, "mu": &g.mu, "sd": &g.sd, "b": &b, "thr": &thr} {
		x := a[name]
		if x.descr != "<f8" || len(x.data) == 0 {
			return nil, fmt.Errorf("myna: inl_gate.npz: %s is not an array of doubles", name)
		}
		for i := 0; i+8 <= len(x.data); i += 8 {
			*to = append(*to, math.Float64frombits(binary.LittleEndian.Uint64(x.data[i:])))
		}
	}
	g.b, g.threshold = b[0], thr[0]
	return g, nil
}

func (g *inlineGate) score(f []float64) float64 {
	s := g.b
	for i, v := range f {
		s += (v - g.mu[i]) / g.sd[i] * g.w[i]
	}
	return 1 / (1 + math.Exp(-s))
}

func part(g *image.Gray, x0, y0, x1, y1 float64) *image.Gray {
	w, h := g.Rect.Dx(), g.Rect.Dy()
	r := image.Rect(max(0, int(x0)), max(0, int(y0)), min(w, int(x1)), min(h, int(y1)))
	return g.SubImage(r).(*image.Gray)
}

func cues(text, set string) (n int) {
	for _, r := range text {
		if strings.ContainsRune(set, r) {
			n++
		}
	}
	return n
}

func cjkShare(t string) (share float64, count int) {
	ink := 0
	for _, r := range t {
		if !unicode.IsSpace(r) {
			ink++
		}
		if r >= 0x3040 && r <= 0x9fff || r >= 0xac00 && r <= 0xd7af {
			count++
		}
	}
	return float64(count) / float64(max(1, ink)), count
}

// pageMath is what the display pass leaves for the inline pass.
type pageMath struct {
	inline []mathBox
	shown  [][4]float32
}

func overlapArea(z mathBox, b [4]float32) float64 {
	return max(0, min(z.x1, float64(b[2]))-max(z.x0, float64(b[0]))) * max(0, min(z.y1, float64(b[3]))-max(z.y0, float64(b[1])))
}

func boxWords(s *segment) {
	s.words = []word{{s.box, s.text}}
}

// displayMath reads the formulas standing on their own lines into the lines.
func (e *Engine) displayMath(g *image.Gray, segs []segment) ([]segment, *pageMath, error) {
	if !slices.ContainsFunc(segs, func(s segment) bool { return cues(s.text, allCueSet) > 0 }) {
		return segs, nil, nil
	}
	boxes, err := e.math.detect(g, mathThreshold, inlineThreshold)
	if err != nil {
		return nil, nil, err
	}
	pm := &pageMath{}
	var display []mathBox
	for _, b := range boxes {
		if b.class == 1 {
			pm.inline = append(pm.inline, b)
		} else {
			display = append(display, b)
		}
	}
	W, H := float64(g.Rect.Dx()), float64(g.Rect.Dy())
	var hs []float64
	for _, s := range segs {
		if s.size != 0 {
			hs = append(hs, s.size)
		}
	}
	size := 0.0
	if len(hs) > 0 {
		size = median(hs)
	}
	slices.SortStableFunc(display, func(a, b mathBox) int { return int(sign(b.score - a.score)) })
	used := map[int]bool{}
	var made []segment
	add := func(box [4]float32, latex string, conf, height float64) {
		s := segment{text: "$$" + latex + "$$", box: box, size: size, conf: conf, line: 30_000 + len(made)}
		if size == 0 {
			s.size = height
		}
		boxWords(&s)
		made = append(made, s)
	}
	for _, z := range display {
		z.x0, z.y0, z.x1, z.y1 = max(0, z.x0), max(0, z.y0), min(W, z.x1), min(H, z.y1)
		if z.x1-z.x0 < 4 || z.y1-z.y0 < 4 {
			continue
		}
		var cover []int
		for k, s := range segs {
			if used[k] {
				continue
			}
			b := s.box
			cx, cy := (float64(b[0])+float64(b[2]))/2, (float64(b[1])+float64(b[3]))/2
			area := max(1, float64((b[2]-b[0])*(b[3]-b[1])))
			if z.x0 <= cx && cx <= z.x1 && z.y0 <= cy && cy <= z.y1 || overlapArea(z, b) >= 0.5*area {
				cover = append(cover, k)
			}
		}
		if len(cover) == 0 {
			continue
		}
		// an equation label sits at the formula's edge and stays text
		var labels, body []int
		for _, k := range cover {
			b := segs[k].box
			cx := (float64(b[0]) + float64(b[2])) / 2
			if equationLabel.MatchString(strings.TrimSpace(segs[k].text)) && !(z.x0+0.25*(z.x1-z.x0) <= cx && cx <= z.x1-0.25*(z.x1-z.x0)) {
				labels = append(labels, k)
			} else {
				body = append(body, k)
			}
		}
		if len(body) == 0 {
			continue
		}
		var all strings.Builder
		for _, k := range body {
			all.WriteString(segs[k].text)
		}
		if share, n := cjkShare(all.String()); share > 0.2 && n >= 3 {
			continue // the reader knows Latin and Greek formulas only
		}
		m := mathMargin * max(z.y1-z.y0, 4)
		crop := part(g, z.x0-m, z.y0-m, z.x1+m, z.y1+m)
		if crop.Rect.Dx()*crop.Rect.Dy() < 64 {
			continue
		}
		latex, conf, err := e.math.read(crop)
		if err != nil {
			return nil, nil, err
		}
		rows, err := e.readRows(g, z, segs, body, labels)
		if err != nil {
			return nil, nil, err
		}
		if len(rows.latex) > 0 {
			var eq []float64
			ok := false
			for i, l := range rows.latex {
				if rows.join[i] != "" {
					continue
				}
				if l == "" || !mathContent(l) {
					ok = false
					eq = nil
					break
				}
				ok, eq = true, append(eq, rows.conf[i])
			}
			mean := 0.0
			for _, v := range eq {
				mean += v / float64(len(eq))
			}
			if ok && mean >= mathSure && (mean >= conf || latex == "" || conf < mathSure) {
				for _, k := range body {
					used[k] = true
				}
				lines := slices.Clone(rows.latex)
				for i, j := range rows.join {
					if j != "" {
						lines[i] = `\text{` + j + `}`
					}
				}
				add([4]float32{float32(z.x0), float32(z.y0), float32(z.x1), float32(z.y1)},
					`\begin{array}{l}`+strings.Join(lines, ` \\ `)+`\end{array}`, mean, z.y1-z.y0)
				continue
			}
		}
		if latex == "" || conf < mathSure || !mathContent(latex) {
			continue
		}
		for _, k := range body {
			used[k] = true
		}
		add([4]float32{float32(z.x0), float32(z.y0), float32(z.x1), float32(z.y1)}, latex, conf, z.y1-z.y0)
	}
	for _, s := range made {
		pm.shown = append(pm.shown, s.box)
	}
	if len(made) == 0 {
		return segs, pm, nil
	}
	var out []segment
	for k, s := range segs {
		if !used[k] {
			out = append(out, s)
		}
	}
	return append(out, made...), pm, nil
}

type rowReads struct {
	latex []string
	conf  []float64
	join  []string // a row that is only a word joining equations, as text
}

var (
	textWrap = regexp.MustCompile(`\\(mathrm|text|operatorname)\s*\{([^{}]*)\}`)
	joinWord = regexp.MustCompile(`^[A-Za-z]{1,4}$`)
)

// readRows reads a box holding several equations one at a time.
func (e *Engine) readRows(g *image.Gray, z mathBox, segs []segment, body, labels []int) (rowReads, error) {
	var out rowReads
	ix, iy := int(max(0, z.x0)), int(max(0, z.y0))
	box := part(g, float64(ix), float64(iy), z.x1, z.y1)
	if box.Rect.Dx()*box.Rect.Dy() < 256 {
		return out, nil
	}
	local := func(ids []int) (out [][4]float64) {
		for _, k := range ids {
			b := segs[k].box
			out = append(out, [4]float64{float64(b[0]) - float64(ix), float64(b[1]) - float64(iy), float64(b[2]) - float64(ix), float64(b[3]) - float64(iy)})
		}
		return out
	}
	p, w, h := pixels(box)
	rows := mathPieces(inkOf(p, w, h), local(body))
	if len(rows) > 0 && len(labels) > 0 {
		lab := local(labels)
		rows = slices.DeleteFunc(rows, func(r [4]int) bool {
			return slices.ContainsFunc(lab, func(l [4]float64) bool {
				return min(float64(r[2]), l[2])-max(float64(r[0]), l[0]) > 0.5*float64(r[2]-r[0]) && min(float64(r[3]), l[3]) > max(float64(r[1]), l[1])
			})
		})
		if len(rows) < 2 {
			return out, nil
		}
	}
	for _, r := range rows {
		m := mathMargin * float64(max(r[3]-r[1], 4))
		latex, conf, err := e.math.read(part(g, float64(ix+r[0])-m, float64(iy+r[1])-m, float64(ix+r[2])+m, float64(iy+r[3])+m))
		if err != nil {
			return out, err
		}
		join := ""
		if wd := strings.Trim(textWrap.ReplaceAllString(latex, "${2}"), " .,"); joinWord.MatchString(wd) && !mathContent(latex) {
			join = wd
		}
		out.latex, out.conf, out.join = append(out.latex, latex), append(out.conf, conf), append(out.join, join)
	}
	return out, nil
}

// mathPieces finds the separate equations in a box's ink: columns parted by
// wide gaps, and rows within them that the line finder also saw apart.
func mathPieces(ink bitmap, lines [][4]float64) [][4]int {
	w, h := ink.w, ink.h
	if h < 12 || w < 12 || len(lines) < 2 {
		return nil
	}
	var tall []float64
	for _, l := range lines {
		tall = append(tall, l[3]-l[1])
	}
	mh := median(tall)
	if mh < 4 {
		return nil
	}
	inked := make([]bool, w)
	for i, v := range ink.pix {
		inked[i%w] = inked[i%w] || v != 0
	}
	var cols [][2]int
	prev := 0
	for x := 0; x < w; x++ {
		if inked[x] {
			continue
		}
		from := x
		for x < w && !inked[x] {
			x++
		}
		if from > 0 && x < w && float64(x-from) >= max(1.5*mh, 0.04*float64(w)) {
			cols = append(cols, [2]int{prev, from})
			prev = x
		}
	}
	cols = append(cols, [2]int{prev, w})
	var out [][4]int
	for _, col := range cols {
		c0, c1 := col[0], col[1]
		cw := c1 - c0
		sub := bitmap{cw, h, make([]uint8, cw*h)}
		for y := range h {
			copy(sub.pix[y*cw:(y+1)*cw], ink.pix[y*w+c0:y*w+c1])
		}
		var ls [][4]float64
		for _, l := range lines {
			if c := (l[0] + l[2]) / 2; float64(c0) <= c && c < float64(c1) {
				ls = append(ls, l)
			}
		}
		slices.SortStableFunc(ls, func(a, b [4]float64) int { return int(sign((a[1] + a[3]) - (b[1] + b[3]))) })
		var clusters [][2]float64
		for _, l := range ls {
			if n := len(clusters); n > 0 {
				t0, t1 := clusters[n-1][0], clusters[n-1][1]
				if min(t1, l[3])-max(t0, l[1]) > 0.5*min(t1-t0, l[3]-l[1]) {
					clusters[n-1] = [2]float64{min(t0, l[1]), max(t1, l[3])}
					continue
				}
			}
			clusters = append(clusters, [2]float64{l[1], l[3]})
		}
		row := make([]float32, h)
		for i, v := range sub.pix {
			row[i/cw] += float32(v)
		}
		const third = float32(1.0) / 3
		prof := make([]float32, h)
		for y := range h {
			for k := max(y-1, 0); k <= min(y+1, h-1); k++ {
				prof[y] += float32(row[k] * third)
			}
		}
		bounds := []int{0}
		if len(clusters) >= 2 {
			var high [][2]int // glyphs taller than a row
			for _, r := range sub.boxes() {
				if float64(r[3]-r[1]) >= 1.2*mh {
					high = append(high, [2]int{r[1], r[3]})
				}
			}
			var peaks []float64
			for _, c := range clusters {
				from := max(0, int(c[0]))
				to := min(h, max(int(c[0])+1, int(c[1])))
				top := float32(0)
				for _, v := range prof[min(from, to):to] {
					top = max(top, v)
				}
				peaks = append(peaks, float64(top))
			}
			peak := median(peaks)
			for i := 1; i < len(clusters); i++ {
				a, b := clusters[i-1], clusters[i]
				ca, cb := int(max(0, (a[0]+a[1])/2)), int(min(float64(h), (b[0]+b[1])/2))
				if cb-ca < 3 {
					continue
				}
				at := ca
				for y := ca; y < cb; y++ {
					if prof[y] < prof[at] {
						at = y
					}
				}
				if float64(prof[at]) > 0.35*peak {
					continue
				}
				longest := 0
				for y := ca; y < cb; y++ {
					run := 0
					for _, v := range sub.pix[y*cw : (y+1)*cw] {
						if v != 0 {
							run++
							longest = max(longest, run)
						} else {
							run = 0
						}
					}
				}
				if float64(longest) >= 1.2*mh { // a fraction bar or rule between them
					continue
				}
				if slices.ContainsFunc(high, func(t [2]int) bool { return t[0] <= ca && t[1] >= cb }) {
					continue
				}
				bounds = append(bounds, at)
			}
		}
		bounds = append(bounds, h)
		for i := 1; i < len(bounds); i++ {
			r0, r1 := bounds[i-1], bounds[i]
			x0, y0, x1, y1 := cw, r1, -1, -1
			for y := r0; y < r1; y++ {
				for x := range cw {
					if sub.pix[y*cw+x] != 0 {
						x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
					}
				}
			}
			if y1 < 0 || y1-y0 < 3 {
				continue
			}
			out = append(out, [4]int{c0 + x0, y0, c0 + x1 + 1, y1 + 1})
		}
	}
	if len(out) < 2 {
		return nil
	}
	return out
}

func inkOf(p []byte, w, h int) bitmap {
	ink := inkPlane(cv.Image{W: w, H: h, Ch: 1, Pix: p}, false)
	b := bitmap{w, h, make([]uint8, w*h)}
	for i, v := range ink.Pix {
		if v > 0.5 {
			b.pix[i] = 1
		}
	}
	return b
}

// lexical reports that the word list knows every one of the words.
func (e *Engine) lexical(core []string) bool {
	for _, c := range core {
		if len([]rune(c)) < 2 || strings.ContainsFunc(c, func(r rune) bool { return !unicode.IsLetter(r) }) || !e.words().has(strings.ToLower(c)) {
			return false
		}
	}
	return len(core) > 0
}

// proposeMath reads lines that look like displayed formulas but were not
// boxed, on pages with much maths.
func (e *Engine) proposeMath(g *image.Gray, segs []segment) ([]segment, error) {
	shown, n := 0, 0
	for _, s := range segs {
		if strings.Contains(s.text, "$$") {
			shown++
		}
		n += cues(s.text, allCueSet)
	}
	if shown == 0 && n < proposeCues {
		return segs, nil
	}
	var wide [][4]float32
	for _, s := range segs {
		if s.text != "" && !strings.Contains(s.text, "$") {
			wide = append(wide, s.box)
		}
	}
	if len(wide) == 0 {
		return segs, nil
	}
	wmax := float32(0)
	for _, b := range wide {
		wmax = max(wmax, b[2]-b[0])
	}
	var x0s, x1s []float32
	for _, b := range wide {
		if float64(b[2]-b[0]) >= 0.5*float64(wmax) {
			x0s, x1s = append(x0s, b[0]), append(x1s, b[2])
		}
	}
	cx0, cx1 := float64(median32(x0s)), float64(median32(x1s))
	width, mid := max(1, cx1-cx0), (cx0+cx1)/2
	W, H := g.Rect.Dx(), g.Rect.Dy()
	var cand []int
	for k, s := range segs {
		t := strings.TrimSpace(s.text)
		if s.text == "" || strings.Contains(t, "$") || len([]rune(t)) < 2 || equationLabel.MatchString(t) {
			continue
		}
		nc := cues(t, allCueSet)
		first := []rune(t)[0]
		if !((first == '=' || first == '∴') && nc >= 1 || nc >= 2) {
			continue
		}
		var words []string
		for _, w := range strings.Fields(t) {
			w = strings.Trim(w, `.,;:!?'"()[]`)
			if len([]rune(w)) >= 3 && !strings.ContainsFunc(w, func(r rune) bool { return !unicode.IsLetter(r) }) {
				words = append(words, w)
			}
		}
		if len(words) >= 3 {
			known := 0
			for _, w := range words {
				if e.words().has(strings.ToLower(w)) {
					known++
				}
			}
			if float64(known) >= 0.5*float64(len(words)) {
				continue
			}
		}
		b := s.box
		wd := float64(b[2] - b[0])
		if !(math.Abs((float64(b[0])+float64(b[2]))/2-mid) < 0.08*width && wd < 0.8*width || wd < 0.6*width) {
			continue
		}
		cand = append(cand, k)
	}
	out := slices.Clone(segs)
	made := 0
	for _, k := range cand[:min(len(cand), proposeMost)] {
		s := segs[k]
		b := s.box
		h := float64(b[3] - b[1])
		m := mathMargin * max(h, 4)
		crop := g.SubImage(image.Rect(max(0, int(float64(b[0])-m)), max(0, int(float64(b[1])-m)),
			min(W, int(float64(b[2])+m)), min(H, int(float64(b[3])+m)))).(*image.Gray)
		if crop.Rect.Dx()*crop.Rect.Dy() < 64 {
			continue
		}
		latex, conf, err := e.math.read(crop)
		if err != nil {
			return nil, err
		}
		if latex == "" || conf < mathSure || !mathContent(latex) || inlinePlain(latex) {
			continue
		}
		size := s.size
		if size == 0 {
			size = h
		}
		n := segment{text: "$$" + latex + "$$", box: b, size: size, conf: conf, line: 31_000 + made}
		boxWords(&n)
		out[k] = n
		made++
	}
	return out, nil
}

// inlineFeatures describe one inline read for the gate.
func inlineFeatures(z mathBox, conf float64, latex string, covered, core []string, lexical bool, s segment, idx int, boxes, shown, cueCount int) []float64 {
	w := []rune(strings.Join(covered, " "))
	n := float64(max(len(w), 1))
	letters, digits := 0, 0
	for _, r := range w {
		if unicode.IsLetter(r) {
			letters++
		}
		if isDigitRune(r) {
			digits++
		}
	}
	single := 1.0
	for _, c := range core {
		if len([]rune(c)) > 1 {
			single = 0
		}
	}
	has := latex != ""
	h := max(z.y1-z.y0, 1)
	size := s.size
	if size == 0 {
		size = h
	}
	return []float64{z.score, conf, flag(has), float64(min(len([]rune(latex)), 60)) / 60,
		flag(strings.ContainsAny(latex, "^_")), flag(bigMath.MatchString(latex)), flag(greek.MatchString(latex)), flag(relation.MatchString(latex)),
		flag(has && mathContent(latex)), flag(!has || inlinePlain(latex)), flag(has && structured.MatchString(latex)),
		flag(lexical), s.conf, float64(idx) / float64(max(len(s.words), 1)), flag(idx == len(s.words)),
		float64(letters) / n, float64(digits) / n, float64(min(len(core), 6)) / 6, single,
		float64(min(boxes, 60)) / 60, float64(min(shown, 20)) / 20, float64(min(cueCount, 60)) / 60,
		min((z.x1-z.x0)/h, 20) / 20, h / max(size, 1)}
}

var (
	bigMath  = regexp.MustCompile(`\\(frac|sqrt|sum|int|prod|lim|partial|infty)`)
	greek    = regexp.MustCompile(`\\(alpha|beta|gamma|delta|epsilon|varepsilon|theta|vartheta|lambda|mu|nu|xi|pi|rho|sigma|tau|phi|varphi|chi|psi|omega|Gamma|Delta|Theta|Lambda|Xi|Pi|Sigma|Phi|Psi|Omega)`)
	relation = regexp.MustCompile(`[=<>+\-]|\\(leq?|geq?|neq|times|cdot|pm)`)
)

// inlineMath sets inline formulas into the lines of text blocks.
func (e *Engine) inlineMath(g *image.Gray, segs []segment, blocks []block, pm *pageMath) error {
	if pm == nil || len(pm.inline) == 0 {
		return nil
	}
	inText := map[int]bool{}
	for _, b := range blocks {
		if oneOf(b.label, "text", "list", "footnote") {
			for _, i := range b.segs {
				inText[i] = true
			}
		}
	}
	n := 0
	for _, s := range segs {
		n += cues(s.text, mathCueSet)
	}
	if len(pm.shown) == 0 && n < inlineCues {
		return nil
	}
	W, H := float64(g.Rect.Dx()), float64(g.Rect.Dy())
	boxes := slices.Clone(pm.inline)
	slices.SortStableFunc(boxes, func(a, b mathBox) int { return int(sign(b.score - a.score)) })
	for _, z := range boxes {
		z.x0, z.y0, z.x1, z.y1 = max(0, z.x0), max(0, z.y0), min(W, z.x1), min(H, z.y1)
		if z.x1-z.x0 < 4 || z.y1-z.y0 < 4 || slices.ContainsFunc(pm.shown, func(d [4]float32) bool { return overlapArea(z, d) > 0 }) {
			continue
		}
		cy := (z.y0 + z.y1) / 2
		host := slices.IndexFunc(segs, func(s segment) bool {
			b := s.box
			return len(s.words) > 0 && !strings.Contains(s.text, "$$") && float64(b[1]) <= cy && cy <= float64(b[3]) &&
				min(z.x1, float64(b[2]))-max(z.x0, float64(b[0])) > 0
		})
		if host < 0 || !inText[host] {
			continue
		}
		s := &segs[host]
		var idx []int
		for j, w := range s.words {
			if c := (float64(w.box[0]) + float64(w.box[2])) / 2; z.x0-2 <= c && c <= z.x1+2 {
				idx = append(idx, j)
			}
		}
		if len(idx) == 0 || idx[len(idx)-1]-idx[0] != len(idx)-1 {
			continue
		}
		var covered, core []string
		skip := false
		for _, j := range idx {
			t := s.words[j].text
			share, _ := cjkShare(t)
			skip = skip || strings.Contains(t, "$") || share > 0
			covered = append(covered, t)
			core = append(core, strings.Trim(t, `.,;:!?'"()[]‘’“”`))
		}
		if skip {
			continue
		}
		known := e.lexical(core)
		m := mathMargin * max(z.y1-z.y0, 4)
		crop := part(g, z.x0-m, z.y0-m, z.x1+m, z.y1+m)
		if crop.Rect.Dx()*crop.Rect.Dy() < 64 {
			continue
		}
		latex, conf, err := e.math.read(crop)
		if err != nil {
			return err
		}
		f := inlineFeatures(z, conf, latex, covered, core, known, *s, len(idx), len(pm.inline), len(pm.shown), n)
		if latex == "" || e.gate.score(f) < e.gate.threshold {
			continue
		}
		union := s.words[idx[0]].box
		for _, j := range idx {
			union = unionOf([][4]float32{union, s.words[j].box})
		}
		set := "$" + latex + "$"
		if tail := []rune(s.words[idx[len(idx)-1]].text); len(tail) > 0 && strings.ContainsRune(",.;:", tail[len(tail)-1]) &&
			!strings.HasSuffix(strings.TrimRightFunc(latex, unicode.IsSpace), string(tail[len(tail)-1])) {
			set += string(tail[len(tail)-1])
		}
		words := append(slices.Clone(s.words[:idx[0]]), word{union, set})
		s.words = append(words, s.words[idx[len(idx)-1]+1:]...)
		var text []string
		for _, w := range s.words {
			if w.text != "" {
				text = append(text, w.text)
			}
		}
		s.text = strings.Join(text, " ")
	}
	return nil
}
