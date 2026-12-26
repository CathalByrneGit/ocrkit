package pleias

// math1d.py: after the text reader, lines routed as maths are read again by
// Math1D, and its LaTeX replaces the draft when a small classifier accepts
// it.

import (
	"errors"
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

// linear is one of the bundle's logistic classifiers.
type linear struct {
	Idx []int     `json:"idx"`
	W   []float64 `json:"w"`
	Mu  []float64 `json:"mu"`
	SD  []float64 `json:"sd"`
	B   float64   `json:"b"`
}

// score is the classifier's probability for features x.
func (l *linear) score(x []float64) float64 {
	z := l.B
	for i := 0; i < len(l.W) && i < len(x) && i < len(l.Mu) && i < len(l.SD); i++ {
		z += l.W[i] * (x[i] - l.Mu[i]) / l.SD[i]
	}
	return 1 / (1 + math.Exp(-math.Max(-30, math.Min(30, z))))
}

type mathReader struct {
	e       *Engine
	parts   [][]string
	cont    int // id of \cont, or -1
	height  int
	maxW    int
	layers  int
	heads   int
	dim     int
	maxLen  int
	pregate *linear
	accept  *linear
}

// mathReader loads the maths settings once; nil means the bundle has none.
func (e *Engine) mathReader() (*mathReader, error) {
	e.mathOnce.Do(func() {
		if !e.b.Has("math_enc") || !e.b.Has("math_dec") {
			return
		}
		var cfg struct {
			H      int `json:"H"`
			MaxW   int `json:"max_w"`
			D      int `json:"d"`
			Layers int `json:"dec_layers"`
			Heads  int `json:"heads"`
			MaxLen int `json:"max_len"`
		}
		var vocab struct {
			Base   []string `json:"base_itos"`
			Merges [][]int  `json:"merges"`
			Itos   []string `json:"itos"`
		}
		for key, v := range map[string]any{"math_config": &cfg, "math_vocab": &vocab} {
			ok, err := e.b.config(key, v)
			if err == nil && !ok {
				err = errors.New("pleias bundle: the maths models have no " + key)
			}
			if err != nil {
				e.mathErr = err
				return
			}
		}
		if cfg.Heads < 1 || cfg.Layers < 1 || cfg.D < cfg.Heads {
			e.mathErr = errors.New("pleias bundle: bad maths config")
			return
		}
		m := &mathReader{e: e, cont: slices.Index(vocab.Itos, `\cont`), height: cfg.H, maxW: cfg.MaxW,
			layers: cfg.Layers, heads: cfg.Heads, dim: cfg.D / cfg.Heads, maxLen: cfg.MaxLen}
		if m.parts, e.mathErr = mathParts(vocab.Base, vocab.Merges); e.mathErr != nil {
			return
		}
		for key, p := range map[string]**linear{"pregate": &m.pregate, "accept": &m.accept} {
			l := &linear{}
			ok, err := e.b.config(key, l)
			if err != nil {
				e.mathErr = err
				return
			}
			if ok {
				*p = l
			}
		}
		e.maths = m
	})
	return e.maths, e.mathErr
}

// crop is line_crop then prep_h: the line's quad, grown 4 px, straightened
// onto white, at the reader's height.
func (m *mathReader) crop(g *gray, l pageLine) *gray {
	var p [4][2]float32
	var cx, cy float32
	for i, q := range l.Quad {
		p[i] = [2]float32{float32(q.X), float32(q.Y)}
		cx, cy = cx+p[i][0], cy+p[i][1]
	}
	cx, cy = cx/4, cy/4
	side := func(a, b int) float32 { return norm32(p[a][0]-p[b][0], p[a][1]-p[b][1]) }
	w := max(8, roundEven(float64(max(side(1, 0), side(2, 3)))))
	h := max(8, roundEven(float64(max(side(3, 0), side(2, 1)))))
	sign := func(v float32) float32 {
		switch {
		case v > 0:
			return 4
		case v < 0:
			return -4
		}
		return 0
	}
	for i := range p {
		p[i] = [2]float32{p[i][0] + sign(p[i][0]-cx), p[i][1] + sign(p[i][1]-cy)}
	}
	dst := [4][2]float32{{0, 0}, {float32(w + 7), 0}, {float32(w + 7), float32(h + 7)}, {0, float32(h + 7)}}
	c := warpWhite(g, perspective(p, dst), w+8, h+8)
	nw := max(16, min(m.maxW, roundEven(float64(c.W)*float64(m.height)/float64(c.H))))
	if c.H > m.height {
		return resizeArea(c, nw, m.height)
	}
	return resizeCubic(c, nw, m.height)
}

type formula struct {
	text string
	conf float64
}

// read decodes crops in batches of like width. forced opens every formula
// with \cont.
func (m *mathReader) read(crops []*gray, forced bool) ([]formula, error) {
	order := make([]int, len(crops))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return crops[order[a]].W < crops[order[b]].W })
	out := make([]formula, len(crops))
	for start := 0; start < len(order); {
		end := start + 1
		for end < len(order) && end-start < 64 && float64(crops[order[end]].W) <= 2.5*float64(crops[order[start]].W) {
			end++
		}
		sel := make([]*gray, end-start)
		for j, i := range order[start:end] {
			sel[j] = crops[i]
		}
		res, err := m.decode(sel, forced)
		if err != nil {
			return nil, err
		}
		for j, i := range order[start:end] {
			out[i] = res[j]
		}
		start = end
	}
	return out, nil
}

// takeRows keeps rows of the given axis of a float tensor.
func takeRows(t *onnx.Tensor, axis int, rows []int) *onnx.Tensor {
	outer, inner := 1, 1
	for _, d := range t.Shape[:axis] {
		outer *= d
	}
	for _, d := range t.Shape[axis+1:] {
		inner *= d
	}
	shape := slices.Clone(t.Shape)
	shape[axis] = len(rows)
	out := onnx.NewFloat(shape...)
	for o := 0; o < outer; o++ {
		for k, r := range rows {
			copy(out.F[(o*len(rows)+k)*inner:][:inner], t.F[(o*t.Shape[axis]+r)*inner:])
		}
	}
	return out
}

func (m *mathReader) decode(crops []*gray, forced bool) ([]formula, error) {
	B, W := len(crops), 0
	for _, c := range crops {
		W = max(W, c.W)
	}
	W = (W + 7) / 8 * 8
	x := onnx.NewFloat(B, 1, m.height, W)
	ws := make([]int64, B)
	for i, c := range crops {
		ws[i] = int64(c.W)
		for y := 0; y < m.height; y++ {
			for xx := 0; xx < c.W; xx++ {
				x.F[(i*m.height+y)*W+xx] = 1 - float32(c.Pix[y*c.W+xx])/255
			}
		}
	}
	mem, err := m.e.run("math_enc", x, onnx.FromInts(ws, B))
	if err != nil {
		return nil, err
	}
	ck, cv, mask := mem[0], mem[1], mem[2]
	sk := onnx.NewFloat(m.layers, B, m.heads, 0, m.dim)
	sv := onnx.NewFloat(m.layers, B, m.heads, 0, m.dim)
	alive := make([]int, B)
	tok := make([]int64, B)
	for i := range alive {
		alive[i], tok[i] = i, 1
	}
	ids, sums := make([][]int, B), make([]float64, B)
	for step := 0; step < m.maxLen && len(alive) > 0; step++ {
		res, err := m.e.run("math_dec", onnx.FromInts(tok, len(tok)), onnx.FromInts([]int64{int64(step)}, 1), sk, sv, ck, cv, mask)
		if err != nil {
			return nil, err
		}
		lg := res[0]
		sk, sv = res[1], res[2]
		V := lg.Shape[1]
		var keep []int
		next := make([]int64, 0, len(alive))
		for j, i := range alive {
			row := lg.F[j*V : (j+1)*V]
			id, pr := m.cont, 1.0
			if step > 0 || !forced || m.cont < 0 {
				if step == 0 && m.cont >= 0 {
					row[m.cont] = -1e9 // a formula cannot open with \cont
				}
				id = argmaxRow(row)
				den := 0.0
				for _, v := range row {
					den += float64(exp32(v - row[id]))
				}
				pr = 1 / den
			}
			if id == 2 {
				continue
			}
			ids[i] = append(ids[i], id)
			sums[i] += pr
			keep = append(keep, j)
			next = append(next, int64(id))
		}
		if len(keep) < len(alive) && len(keep) > 0 {
			sk, sv = takeRows(sk, 1, keep), takeRows(sv, 1, keep)
			ck, cv = takeRows(ck, 1, keep), takeRows(cv, 1, keep)
			mask = takeRows(mask, 0, keep)
		}
		kept := make([]int, len(keep))
		for k, j := range keep {
			kept[k] = alive[j]
		}
		alive, tok = kept, next
	}
	out := make([]formula, B)
	for i := range out {
		out[i].text = mathText(ids[i], m.parts)
		if len(ids[i]) > 0 {
			out[i].conf = sums[i] / float64(len(ids[i]))
		}
	}
	return out, nil
}

var plainLatex = regexp.MustCompile(`\\[a-zA-Z]+|[{}$^_\\]`)

// plain drops LaTeX syntax and white space.
func plain(s string) []rune {
	var out []rune
	for _, r := range plainLatex.ReplaceAllString(s, "") {
		if !pyIsSpace(r) {
			out = append(out, r)
		}
	}
	return out
}

// pyIsDigit is str.isdigit: decimal digits, and superscript, subscript and
// circled ones.
func pyIsDigit(r rune) bool {
	return unicode.IsDigit(r) || r == 0xB2 || r == 0xB3 || r == 0xB9 || r == 0x2070 ||
		r >= 0x2074 && r <= 0x2079 || r >= 0x2080 && r <= 0x2089 || r >= 0x2460 && r <= 0x249B || r >= 0x2776 && r <= 0x2793
}

// editDistance is _ned: Levenshtein distance over the longer length.
func editDistance(a, b []rune) float64 {
	if len(a) == 0 && len(b) == 0 {
		return 0
	}
	prev := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i, ca := range a {
		cur := make([]int, len(b)+1)
		cur[0] = i + 1
		for j, cb := range b {
			d := prev[j]
			if ca != cb {
				d++
			}
			cur[j+1] = min(prev[j+1]+1, cur[j]+1, d)
		}
		prev = cur
	}
	return float64(prev[len(b)]) / float64(max(len(a), len(b)))
}

type mathStats struct{ count, most, share, lineHeight float64 }

// features is accept_feats.
func mathFeatures(l pageLine, reading string, readConf float64, st mathStats) []float64 {
	d, r := []rune(l.Text), []rune(reading)
	n := float64(max(1, len(d)))
	rp, dp := plain(reading), plain(l.Text)
	count := func(f func(rune) bool) float64 {
		c := 0.0
		for _, x := range d {
			if f(x) {
				c++
			}
		}
		return c / n
	}
	flag := func(b bool) float64 {
		if b {
			return 1
		}
		return 0
	}
	rn := float64(max(1, len(r)))
	return []float64{
		readConf, l.Conf, l.PM, flag(l.HW), math.Log1p(float64(len(d))), math.Log1p(float64(len(rp))),
		float64(len(rp)+1) / float64(len(dp)+1), editDistance(dp[:min(300, len(dp))], rp[:min(300, len(rp))]),
		count(pyIsDigit), count(unicode.IsLetter), count(unicode.IsUpper),
		count(func(x rune) bool { return strings.ContainsRune("=+-*/<>^_()[]{}|", x) }),
		float64(strings.Count(l.Text, " ")) / n, flag(strings.Contains(l.Text, "=")),
		count(func(x rune) bool { return x > 127 }),
		float64(strings.Count(reading, `\`)) / rn, float64(strings.Count(reading, "$")) / rn,
		math.Log1p(st.count), st.most, st.share, (l.BBox.Y1 - l.BBox.Y0) / math.Max(1, st.lineHeight),
	}
}

// applyMath is Math1DReader.apply: it re-reads the lines routed as maths and
// returns how many it replaced.
func (e *Engine) applyMath(g *gray, lines []pageLine) (int, error) {
	var sel []int
	for i, l := range lines {
		if l.Maths && !l.HW {
			sel = append(sel, i)
		}
	}
	if len(sel) == 0 {
		return 0, nil
	}
	m, err := e.mathReader()
	if m == nil || err != nil {
		return 0, err
	}
	var st mathStats
	var heights []float64
	for _, l := range lines {
		if !l.HW {
			heights = append(heights, l.BBox.Y1-l.BBox.Y0)
		}
		if l.PM >= 0.5 {
			st.count++
		}
		st.most = math.Max(st.most, l.PM)
	}
	st.share = st.count / float64(max(1, len(lines)))
	sort.Float64s(heights)
	if len(heights) > 0 {
		st.lineHeight = heights[len(heights)/2]
	}
	if st.lineHeight == 0 {
		st.lineHeight = 1
	}
	if pg := m.pregate; pg != nil {
		sel = slices.DeleteFunc(sel, func(i int) bool {
			all := mathFeatures(lines[i], "", 0, st)
			x := make([]float64, 0, len(pg.Idx))
			for _, j := range pg.Idx {
				if j >= 0 && j < len(all) {
					x = append(x, all[j])
				}
			}
			return pg.score(x) < e.cfg.PregateThr
		})
	}
	crops := make([]*gray, len(sel))
	for k, i := range sel {
		crops[k] = m.crop(g, lines[i])
	}
	res, err := m.read(crops, false)
	if err != nil {
		return 0, err
	}
	n := 0
	for k, i := range sel {
		t := res[k].text
		if pyStrip(t) == "" {
			continue
		}
		l := &lines[i]
		if m.accept != nil && m.accept.score(mathFeatures(*l, t, res[k].conf, st)) < e.cfg.AcceptThr {
			continue
		}
		if e.cfg.ProseSplice && strings.Contains(t, "$") && l.Text != "" {
			t = spliceProse(t, l.Text)
		}
		l.Text, l.Math = t, true
		n++
	}
	return n, nil
}

// mathContinuation reads again, opening with \cont, a line that carries on
// a formula; nil when the bundle does not ask for it.
func (e *Engine) mathContinuation(g *gray) (func([]pageLine, []int) error, error) {
	if !e.cfg.FlCont {
		return nil, nil
	}
	return func(lines []pageLine, todo []int) error {
		m, err := e.mathReader()
		if m == nil || err != nil {
			return err
		}
		crops := make([]*gray, len(todo))
		for k, i := range todo {
			crops[k] = m.crop(g, lines[i])
		}
		res, err := m.read(crops, true)
		if err != nil {
			return err
		}
		for k, i := range todo {
			lines[i].Text, lines[i].Cont = res[k].text, true
		}
		return nil
	}, nil
}

var dollars = regexp.MustCompile(`\$\$|\$`)

// continueMath finds, up to three times over, maths lines following one that
// leaves a formula open in the same block, and has read continue them.
func continueMath(ls []pageLine, order, cls, grp []int, read func([]pageLine, []int) error) error {
	var groups []int
	seqs := map[int][]int{}
	for _, i := range order {
		if cls[i] == clsTableHeader || Classes[cls[i]] == "table_cell" {
			continue
		}
		if _, ok := seqs[grp[i]]; !ok {
			groups = append(groups, grp[i])
		}
		seqs[grp[i]] = append(seqs[grp[i]], i)
	}
	open := func(i int) bool {
		n := len(dollars.FindAllString(ls[i].Text, -1))
		if ls[i].Cont {
			n++
		}
		return n%2 == 1
	}
	for range 3 {
		var todo []int
		for _, k := range groups {
			sq := seqs[k]
			for j := 1; j < len(sq); j++ {
				prev, cur := sq[j-1], sq[j]
				if ls[cur].Math && ls[prev].Math && open(prev) && !ls[cur].Cont {
					todo = append(todo, cur)
				}
			}
		}
		if len(todo) == 0 {
			return nil
		}
		if err := read(ls, todo); err != nil {
			return err
		}
	}
	return nil
}
