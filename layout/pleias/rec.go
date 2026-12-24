package pleias

import (
	"maps"
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// rec.py: greedy CTC line reading with the four printed readers (base,
// cjk, rtl, world), and the handwriting readers in hand.go.

var recGroups = [4]string{"base", "cjk", "rtl", "world"}

// read is one line's reading.
type read struct {
	Text string
	HW   bool
	Conf float64
	Emb  []float32 // the base reader's embedding, for rel2; nil otherwise
}

// pyIsSpace is Python's str.isspace for one character.
func pyIsSpace(r rune) bool { return unicode.IsSpace(r) || (r >= 0x1c && r <= 0x1f) }

// pyStrip is Python's str.strip().
func pyStrip(s string) string { return strings.TrimFunc(s, pyIsSpace) }

func pyIsAlpha(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if !unicode.IsLetter(r) {
			return false
		}
	}
	return true
}

// ctcDecode is ctc_decode: collapse repeats, drop blanks (0); id 1 is an
// empty token, id k >= 2 is chars[k-2]. A LaTeX command followed by a
// letter gets a space between them.
func ctcDecode(ids []int, chars []string) string {
	var out []string
	prev := 0
	for _, i := range ids {
		if i != prev && i > 1 {
			tok := chars[i-2]
			if n := len(out); n > 0 {
				last := []rune(out[n-1])
				if len(last) > 1 && last[0] == '\\' && pyIsAlpha(string(last[1:])) {
					if tr := []rune(tok); len(tr) > 0 && pyIsAlpha(string(tr[:1])) {
						out = append(out, " ")
					}
				}
			}
			out = append(out, tok)
		} else if i != prev && i == 1 {
			out = append(out, "")
		}
		prev = i
	}
	return strings.Join(out, "")
}

// ctcGreedy is ctc_greedy over the first n frames of one row of logits
// (C classes per frame): the text and the mean max probability.
func ctcGreedy(lg []float32, n, C int, chars []string) (string, float64) {
	if n <= 0 {
		return "", 0
	}
	ids := make([]int, n)
	var conf float64
	for t := 0; t < n; t++ {
		row := lg[t*C : (t+1)*C]
		am := 0
		for k, v := range row {
			if v > row[am] {
				am = k
			}
		}
		ids[t] = am
		mv := row[am]
		// The sum starts at the max's own term, 1. A term under e^-17
		// (4.1e-8) is below half a float32 step at 1, so adding it would
		// change nothing: skipping it is exact, and most classes of a
		// large alphabet are that far below the max.
		s := float32(1)
		for k, v := range row {
			if d := v - mv; d > -17 && k != am {
				s += exp32(d)
			}
		}
		lse := mv + float32(math.Log(float64(s)))
		conf += float64(float32(math.Exp(float64(mv - lse))))
	}
	return pyStrip(ctcDecode(ids, chars)), conf / float64(n)
}

var ltrRun = regexp.MustCompile(`[0-9A-Za-z\x{00C0}-\x{024F}.,:;%/+()\-]+(?: [0-9A-Za-z\x{00C0}-\x{024F}.,:;%/+()\-]+)*`)

func reverseRunes(s string) string {
	r := []rune(s)
	for i, j := 0, len(r)-1; i < j; i, j = i+1, j-1 {
		r[i], r[j] = r[j], r[i]
	}
	return string(r)
}

// visualRTL is visual_rtl: the reader emits right-to-left text in visual
// order; reverse it, keeping left-to-right runs (numbers, Latin) readable.
func visualRTL(s string) string {
	return ltrRun.ReplaceAllStringFunc(reverseRunes(s), reverseRunes)
}

var scriptRanges = map[string][][2]rune{
	"cjk":   {{0x3040, 0x30FF}, {0x3400, 0x9FFF}, {0xAC00, 0xD7AF}, {0xF900, 0xFAFF}},
	"rtl":   {{0x0590, 0x06FF}, {0x0750, 0x077F}, {0x08A0, 0x08FF}, {0xFB50, 0xFDFF}, {0xFE70, 0xFEFF}},
	"world": {{0x0900, 0x109F}, {0x1780, 0x17FF}, {0x1200, 0x137F}, {0x0530, 0x058F}, {0x10A0, 0x10FF}},
}

// countScriptChars counts the characters of s native to a non-Latin group.
func countScriptChars(s, group string) int {
	n := 0
	for _, r := range s {
		for _, rg := range scriptRanges[group] {
			if r >= rg[0] && r <= rg[1] {
				n++
				break
			}
		}
	}
	return n
}

func norm32(x, y float32) float32 { return float32(math.Sqrt(float64(x*x + y*y))) }

// cropRecLine is crop_rec_line at H px high: the quad when q is given
// (grown by 18% of its height around), else the box.
func cropRecLine(g *gray, q *ocr.Quad, b ocr.Rect, H, maxW int) *gray {
	if q == nil {
		return cropBox(g, b, H, maxW)
	}
	const pad = float32(cropPad)
	var p [4][2]float32
	for i := range p {
		p[i] = [2]float32{float32(q[i].X), float32(q[i].Y)}
	}
	h := (norm32(p[3][0]-p[0][0], p[3][1]-p[0][1]) + norm32(p[2][0]-p[1][0], p[2][1]-p[1][1])) / 2
	w := (norm32(p[1][0]-p[0][0], p[1][1]-p[0][1]) + norm32(p[2][0]-p[3][0], p[2][1]-p[3][1])) / 2
	if h < 3 || w < 3 {
		return nil
	}
	hd, wd := float32(math.Max(float64(h), 1e-3)), float32(math.Max(float64(w), 1e-3))
	up := [2]float32{(p[0][0] - p[3][0]) / hd, (p[0][1] - p[3][1]) / hd}
	side := [2]float32{(p[1][0] - p[0][0]) / wd, (p[1][1] - p[0][1]) / wd}
	off := [4][2]float32{}
	for k := 0; k < 2; k++ {
		off[0][k] = up[k] - side[k]*0.5
		off[1][k] = up[k] + side[k]*0.5
		off[2][k] = -up[k] + side[k]*0.5
		off[3][k] = -up[k] - side[k]*0.5
	}
	for i := range p {
		for k := 0; k < 2; k++ {
			p[i][k] += off[i][k] * pad * h
		}
	}
	h2, w2 := h*(1+2*pad), w+pad*h
	W := int(math.RoundToEven(float64(w2 * float32(H) / h2)))
	if W < 4 || W > maxW {
		return nil
	}
	dst := [4][2]float32{{0, 0}, {float32(W), 0}, {float32(W), float32(H)}, {0, float32(H)}}
	return warp(g, perspective(p, dst), W, H)
}

// makeBatch is _make_batch: crops as ink, padded to a width that is a
// multiple of 4.
func makeBatch(crops []*gray) ([]float32, []int64, int) {
	W := 0
	for _, c := range crops {
		W = max(W, c.W)
	}
	W = (W + 3) / 4 * 4
	x := make([]float32, len(crops)*64*W)
	ws := make([]int64, len(crops))
	for i, c := range crops {
		ws[i] = int64(c.W)
		for y := 0; y < 64; y++ {
			for xx := 0; xx < c.W; xx++ {
				x[(i*64+y)*W+xx] = 1 - float32(c.Pix[y*c.W+xx])/255
			}
		}
	}
	return x, ws, W
}

// runRec reads a batch with the group's reader.
func (e *Engine) runRec(group string, x []float32, ws []int64, W int, wantEmb bool) ([]read, error) {
	n := len(ws)
	out, err := e.run("rec_"+group, onnx.FromFloats(x, n, 1, 64, W), onnx.FromInts(ws, n))
	if err != nil {
		return nil, err
	}
	lg, ln, ink, emb := out[0], out[1].AsInt(), out[2].AsFloat(), out[3]
	T, C := lg.Shape[1], lg.Shape[2]
	D := emb.Shape[1]
	chars := e.b.Vocabs[group]
	res := make([]read, n)
	for j := 0; j < n; j++ {
		text, conf := ctcGreedy(lg.F[j*T*C:(j+1)*T*C], int(ln[j]), C, chars)
		r := read{Text: text, Conf: conf, HW: ink[j*2+1] > ink[j*2]}
		if wantEmb {
			r.Emb = append([]float32(nil), emb.F[j*D:(j+1)*D]...)
		}
		if group == "rtl" {
			r.Text = visualRTL(r.Text)
		}
		res[j] = r
	}
	return res, nil
}

func subset(x []float32, ws []int64, W int, sel []int) ([]float32, []int64) {
	sx := make([]float32, 0, len(sel)*64*W)
	sw := make([]int64, len(sel))
	for k, j := range sel {
		sx = append(sx, x[j*64*W:(j+1)*64*W]...)
		sw[k] = ws[j]
	}
	return sx, sw
}

// readPage is TextRecognizer.read_page for printed pages: each line read
// by the reader its script group routes it to, then the empty-line
// fallback to the base reader and the bilingual recheck. It returns the
// readings by line index and how many crops were dropped.
func (e *Engine) readPage(g *gray, boxes []ocr.Rect, quads map[[4]float64]ocr.Quad, rt routing, strip bool, hw handPage) (map[int]read, int, error) {
	cfg := e.cfg
	type job struct {
		i int
		c *gray
	}
	var jobs []job
	dropped := 0
	add := func(i int, c *gray) {
		if c == nil {
			dropped++
			return
		}
		jobs = append(jobs, job{i, c})
	}
	for i, b := range boxes {
		if cfg.Vertical != 0 && b.Y1-b.Y0 > cfg.Vertical*(b.X1-b.X0) {
			c4 := [4]ocr.Point{{X: b.X0, Y: b.Y0}, {X: b.X1, Y: b.Y0}, {X: b.X1, Y: b.Y1}, {X: b.X0, Y: b.Y1}}
			q1 := ocr.Quad{c4[3], c4[0], c4[1], c4[2]}
			q2 := ocr.Quad{c4[1], c4[2], c4[3], c4[0]}
			add(i, cropRecLine(g, &q1, b, 64, 8192))
			add(i, cropRecLine(g, &q2, b, 64, 8192))
		} else if q, ok := quads[boxKey(b)]; ok && math.Abs(q[1].Y-q[0].Y) > 0.5 {
			add(i, cropRecLine(g, &q, b, 64, 8192))
		} else {
			add(i, cropRecLine(g, nil, b, 64, 8192))
		}
	}
	sort.SliceStable(jobs, func(a, b int) bool { return jobs[a].c.W < jobs[b].c.W })
	cmap := map[int]*gray{}
	for _, j := range jobs {
		cmap[j.i] = j.c
	}
	var chunks [][]job
	var cur []job
	for _, j := range jobs {
		if len(cur) > 0 && ((len(cur)+1)*j.c.W > cfg.RecPix || len(cur) >= 64) {
			chunks = append(chunks, cur)
			cur = nil
		}
		cur = append(cur, j)
	}
	if len(cur) > 0 {
		chunks = append(chunks, cur)
	}
	group := func(i int) int {
		if i < len(rt.Script) {
			am := 0
			for k := 1; k < 4; k++ {
				if rt.Script[i][k] > rt.Script[i][am] {
					am = k
				}
			}
			return am
		}
		return 0
	}
	has := func(g string) bool { return e.b.Has("rec_" + g) }

	out := map[int]read{}
	var order []int // insertion order of out, as Python's dict keeps it
	set := func(i int, r read) {
		if _, ok := out[i]; !ok {
			order = append(order, i)
		}
		out[i] = r
	}
	for _, ch := range chunks {
		crops := make([]*gray, len(ch))
		gOf := make([]int, len(ch))
		for k, j := range ch {
			crops[k], gOf[k] = j.c, group(j.i)
		}
		x, ws, W := makeBatch(crops)
		rows := make([]read, len(ch))
		for gi, gname := range recGroups {
			var sel []int
			for k := range ch {
				if (gOf[k] == gi && has(gname)) || (gi == 0 && !has(recGroups[gOf[k]])) {
					sel = append(sel, k)
				}
			}
			if len(sel) == 0 {
				continue
			}
			sx, sw := subset(x, ws, W, sel)
			rg, err := e.runRec(gname, sx, sw, W, gname == "base")
			if err != nil {
				return nil, 0, err
			}
			for k, j := range sel {
				rows[j] = rg[k]
			}
		}
		for k, j := range ch {
			if old, ok := out[j.i]; !ok || rows[k].Conf > old.Conf {
				set(j.i, rows[k])
			}
		}
	}

	// Lines the router calls handwriting are read again by the handwriting
	// reader of their script.
	setHand := func(i int, text string, conf float64) {
		r := out[i]
		r.Text, r.HW, r.Conf = text, true, conf
		set(i, r)
	}
	hand := func(i int) bool { return hw.forced || i < len(rt.Hand) && (hw.page || rt.Hand[i] >= 0.5) }
	handScore := func(i int) float64 {
		if i < len(rt.Hand) {
			return float64(rt.Hand[i])
		}
		return 0
	}
	stripCrop := func() *gray { return handPrep(stripSub(g, boxes[0])) }
	if !e.PrintedOnly && e.hasHand() && (len(out) > 0 || strip) {
		if strip && len(boxes) > 0 {
			gname := recGroups[group(0)]
			if (hw.forced || handScore(0) >= 0.5) && e.b.Has("rec_hw_"+handModel[gname]) {
				rd, err := e.readHand(gname, []*gray{stripCrop()})
				if err != nil {
					return nil, 0, err
				}
				if pyStrip(rd[0].Text) != "" {
					setHand(0, rd[0].Text, rd[0].Conf)
				}
			}
		} else if len(out) > 0 {
			sel := map[string][]int{}
			keys := slices.Sorted(maps.Keys(out))
			for _, i := range keys {
				gname := recGroups[group(i)]
				if hand(i) && e.b.Has("rec_hw_"+handModel[gname]) {
					sel[gname] = append(sel[gname], i)
				}
			}
			for _, gname := range recGroups {
				var ids []int
				var crops []*gray
				if gname == "base" && hw.page && len(hw.crops) > 0 {
					for _, i := range sel[gname] {
						if c, ok := hw.crops[i]; ok {
							ids, crops = append(ids, i), append(crops, c)
						}
					}
				} else {
					s := slices.Clone(sel[gname])
					sort.SliceStable(s, func(a, b int) bool {
						p, q := boxes[s[a]], boxes[s[b]]
						return p.Y0 < q.Y0 || p.Y0 == q.Y0 && p.X0 < q.X0
					})
					for _, i := range s {
						if c, ok := cmap[i]; ok {
							ids, crops = append(ids, i), append(crops, handPrep(c))
						}
					}
				}
				if len(ids) == 0 {
					continue
				}
				rd, err := e.readHand(gname, crops)
				if err != nil {
					return nil, 0, err
				}
				for k, i := range ids {
					if pyStrip(rd[k].Text) != "" {
						setHand(i, rd[k].Text, rd[k].Conf)
					}
				}
			}
		}
	}

	// Fallback 1: a non-base line read empty or very unsure goes to the
	// handwriting reader if it might be handwriting, else the base reader.
	if cfg.RecEmptyFallback && len(out) > 0 && has("base") {
		var fb, fbHand []int
		for _, i := range order {
			r := out[i]
			gi := group(i)
			if gi == 0 {
				continue
			}
			empty := pyStrip(r.Text) == ""
			if !empty && r.Conf >= 0.45 {
				continue
			}
			pb := 0.0
			if i < len(rt.Script) {
				pb = float64(rt.Script[i][0])
			}
			need := 0.50
			if empty {
				need = 0.20
			}
			_, cropped := cmap[i]
			if !e.PrintedOnly && e.b.Has("rec_hw_latin") && (hw.forced || handScore(i) >= need) {
				if cropped || strip && i == 0 {
					fbHand = append(fbHand, i)
				}
			} else if cropped && (empty || pb >= 0.05) {
				fb = append(fb, i)
			}
		}
		if len(fbHand) > 0 {
			crops := make([]*gray, len(fbHand))
			for k, i := range fbHand {
				if strip && i == 0 {
					crops[k] = stripCrop()
				} else {
					crops[k] = handPrep(cmap[i])
				}
			}
			rd, err := e.readHand("base", crops)
			if err != nil {
				return nil, 0, err
			}
			for k, i := range fbHand {
				if pyStrip(rd[k].Text) != "" && (pyStrip(out[i].Text) == "" || rd[k].Conf > out[i].Conf) {
					setHand(i, rd[k].Text, rd[k].Conf)
				}
			}
		}
		if len(fb) > 0 {
			crops := make([]*gray, len(fb))
			for k, i := range fb {
				crops[k] = cmap[i]
			}
			x, ws, W := makeBatch(crops)
			rg, err := e.runRec("base", x, ws, W, true)
			if err != nil {
				return nil, 0, err
			}
			for k, i := range fb {
				if pyStrip(rg[k].Text) != "" && (pyStrip(out[i].Text) == "" || rg[k].Conf > out[i].Conf) {
					set(i, rg[k])
				}
			}
		}
	}

	// Fallback 2: on a page with at least two strong lines of a non-Latin
	// script, Latin-routed lines that might be that script are re-read.
	if !strip && cfg.BilingualRecheck && len(rt.Script) > 0 && len(out) > 0 {
		type active struct {
			gi int
			g  string
		}
		var act []active
		for gi := 1; gi < 4; gi++ {
			gname := recGroups[gi]
			if !has(gname) {
				continue
			}
			strong, native := 0, 0
			for _, i := range order {
				r := out[i]
				if group(i) == gi && r.Conf >= 0.75 {
					if c := countScriptChars(r.Text, gname); c >= 2 {
						strong++
						native += c
					}
				}
			}
			if strong >= 2 && native >= 5 {
				act = append(act, active{gi, gname})
			}
		}
		for _, a := range act {
			var cands []int
			for _, i := range order {
				r := out[i]
				if _, ok := cmap[i]; ok && group(i) == 0 && !r.HW && i < len(rt.Script) && float64(rt.Script[i][a.gi]) >= 0.05 {
					cands = append(cands, i)
				}
			}
			sort.SliceStable(cands, func(x, y int) bool { return cmap[cands[x]].W < cmap[cands[y]].W })
			for k := 0; k < len(cands); k += 32 {
				sl := cands[k:min(k+32, len(cands))]
				crops := make([]*gray, len(sl))
				for j, i := range sl {
					crops[j] = cmap[i]
				}
				x, ws, W := makeBatch(crops)
				rg, err := e.runRec(a.g, x, ws, W, false)
				if err != nil {
					return nil, 0, err
				}
				for j, i := range sl {
					if countScriptChars(rg[j].Text, a.g) >= 3 && rg[j].Conf > out[i].Conf+0.02 {
						r := rg[j]
						r.Emb = out[i].Emb
						set(i, r)
					}
				}
			}
		}
	}
	return out, dropped, nil
}

// exp32 is a float32 exp (Cephes expf: range reduction by ln 2 and a
// degree-5 polynomial), accurate to about 1 ulp. ctcGreedy calls it once
// per class per frame, where math.Exp's float64 work dominated a page.
func exp32(x float32) float32 {
	if x < -87 {
		return 0
	}
	if x > 88 {
		return float32(math.Inf(1))
	}
	n := float32(math.Floor(float64(x*1.44269504088896341 + 0.5)))
	r := x - n*0.693359375
	r -= n * -2.12194440e-4
	p := float32(1.9875691500e-4)
	p = p*r + 1.3981999507e-3
	p = p*r + 8.3334519073e-3
	p = p*r + 4.1665795894e-2
	p = p*r + 1.6666665459e-1
	p = p*r + 5.0000001201e-1
	y := p*r*r + r + 1
	return y * math.Float32frombits(uint32(int32(n)+127)<<23)
}
