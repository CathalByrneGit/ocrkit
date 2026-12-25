package myna

import (
	"encoding/json"
	"image"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	onnx "github.com/CathalByrneGit/goonnx"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// Formulas on a scan: a detector boxes them and a small encoder-decoder reads
// each box as LaTeX.
const (
	mathLong    = 896
	mathStride  = 8
	mathOverlap = 0.5 // boxes of one class sharing more than this are one
	mathWidth   = 768
	mathTokens  = 160
)

type mathBox struct {
	x0, y0, x1, y1, score float64
	class                 int // 0 on its own line, 1 inline
}

type mathReader struct {
	det, enc, dec *onnx.Model
	vocab         []string
	layers, heads int
	dim, longSide int
	length        int
}

func openMath(dir string) (*mathReader, error) {
	m := &mathReader{}
	var err error
	for _, f := range []struct {
		to   **onnx.Model
		name string
	}{{&m.det, "formdet.onnx"}, {&m.enc, "mathenc.onnx"}, {&m.dec, "mathdec.onnx"}} {
		if *f.to, err = onnx.LoadFile(filepath.Join(dir, f.name)); err != nil {
			return nil, err
		}
	}
	b, err := os.ReadFile(filepath.Join(dir, "mathv1.json"))
	if err != nil {
		return nil, err
	}
	var cfg struct {
		Vocab  []string `json:"vocab"`
		Layers int      `json:"dec_layers"`
		Heads  int      `json:"heads"`
		Dim    int      `json:"d"`
		Len    int      `json:"max_len"`
		Long   int      `json:"detector_long_side"`
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		return nil, err
	}
	m.vocab, m.layers, m.heads, m.dim = cfg.Vocab, cfg.Layers, cfg.Heads, cfg.Dim
	m.length, m.longSide = min(mathTokens, cfg.Len-1), cfg.Long
	if m.longSide == 0 {
		m.longSide = mathLong
	}
	return m, nil
}

// triangle holds the weights Pillow's bilinear filter gives the source pixels
// of each output pixel, in 1/2^22.
func triangle(in, out int) (from []int, weights [][]int) {
	scale := float64(in) / float64(out)
	filter := max(scale, 1)
	for i := range out {
		center := (float64(i) + 0.5) * scale
		lo := max(int(center-filter+0.5), 0)
		hi := min(int(center+filter+0.5), in)
		w := make([]float64, hi-lo)
		sum := 0.0
		for k := range w {
			v := math.Abs((float64(k+lo) - center + 0.5) * (1 / filter))
			if v < 1 {
				w[k] = 1 - v
			}
			sum += w[k]
		}
		q := make([]int, len(w))
		for k := range w {
			q[k] = int(0.5 + w[k]/sum*(1<<22))
		}
		from, weights = append(from, lo), append(weights, q)
	}
	return from, weights
}

// pillowResize resizes a grey image as Pillow's BILINEAR does, which averages
// over the source when shrinking.
func pillowResize(p []byte, w, h, tw, th int) []byte {
	clip := func(v int) byte { return byte(min(max(v>>22, 0), 255)) }
	if tw != w {
		from, weights := triangle(w, tw)
		out := make([]byte, tw*h)
		for y := range h {
			for x := range tw {
				s := 1 << 21
				for k, q := range weights[x] {
					s += int(p[y*w+from[x]+k]) * q
				}
				out[y*tw+x] = clip(s)
			}
		}
		p, w = out, tw
	}
	if th != h {
		from, weights := triangle(h, th)
		out := make([]byte, w*th)
		for y := range th {
			for x := range w {
				s := 1 << 21
				for k, q := range weights[y] {
					s += int(p[(from[y]+k)*w+x]) * q
				}
				out[y*w+x] = clip(s)
			}
		}
		p = out
	}
	return p
}

// pixels copies an image, or a part of one, into a packed slice.
func pixels(g *image.Gray) (p []byte, w, h int) {
	w, h = g.Rect.Dx(), g.Rect.Dy()
	p = make([]byte, w*h)
	for y := range h {
		copy(p[y*w:(y+1)*w], g.Pix[y*g.Stride:])
	}
	return p, w, h
}

func (b mathBox) iou(o mathBox) float64 {
	iw := min(b.x1, o.x1) - max(b.x0, o.x0)
	ih := min(b.y1, o.y1) - max(b.y0, o.y0)
	if iw <= 0 || ih <= 0 {
		return 0
	}
	return iw * ih / ((b.x1-b.x0)*(b.y1-b.y0) + (o.x1-o.x0)*(o.y1-o.y0) - iw*ih)
}

// detect boxes the page's formulas; display and inline are the lowest scores
// taken for each class.
func (m *mathReader) detect(g *image.Gray, display, inline float64) ([]mathBox, error) {
	src, w0, h0 := pixels(g)
	s := float64(m.longSide) / float64(max(h0, w0))
	w, h := max(1, cv.Round(float64(w0)*s)), max(1, cv.Round(float64(h0)*s))
	small := pillowResize(src, w0, h0, w, h)
	W, H := (w+31)/32*32, (h+31)/32*32
	x := make([]float32, W*H)
	for y := range h {
		for c := range w {
			x[y*W+c] = 1 - float32(small[y*w+c])/255
		}
	}
	res, err := m.det.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, 1, 1, H, W)})
	if err != nil {
		return nil, err
	}
	heat, box := res[m.det.Outputs[0].Name], res[m.det.Outputs[1].Name].AsFloat()
	nc, hh, ww := heat.Shape[1], heat.Shape[2], heat.Shape[3]
	logits := heat.AsFloat()
	p := make([]float32, len(logits))
	for i, v := range logits {
		p[i] = sigmoid(v)
	}
	var found []mathBox
	for c := range nc {
		least := float32(display)
		if c == 1 {
			least = float32(inline)
		}
		plane := p[c*hh*ww : (c+1)*hh*ww]
		for y := range hh {
			for xx := range ww {
				v := plane[y*ww+xx]
				if v < least {
					continue
				}
				peak := true
				for dy := max(y-1, 0); dy <= min(y+1, hh-1); dy++ {
					for dx := max(xx-1, 0); dx <= min(xx+1, ww-1); dx++ {
						peak = peak && v >= plane[dy*ww+dx]
					}
				}
				if !peak {
					continue
				}
				at := y*ww + xx
				ox, oy, lw, lh := float64(box[at]), float64(box[hh*ww+at]), float64(box[2*hh*ww+at]), float64(box[3*hh*ww+at])
				cx, cy := (float64(xx)+ox)*mathStride, (float64(y)+oy)*mathStride
				bw, bh := math.Exp(lw)*mathStride, math.Exp(lh)*mathStride
				found = append(found, mathBox{cx - bw/2, cy - bh/2, cx + bw/2, cy + bh/2, float64(v), c})
			}
		}
	}
	slices.SortStableFunc(found, func(a, b mathBox) int {
		switch {
		case a.score > b.score:
			return -1
		case a.score < b.score:
			return 1
		}
		return 0
	})
	var keep []mathBox
	for _, z := range found {
		if !slices.ContainsFunc(keep, func(k mathBox) bool { return k.class == z.class && z.iou(k) >= mathOverlap }) {
			keep = append(keep, z)
		}
	}
	for i := range keep {
		k := &keep[i]
		k.x0, k.y0, k.x1, k.y1 = k.x0/s, k.y0/s, k.x1/s, k.y1/s
	}
	return keep, nil
}

// input scales a formula's ink to the reader's height.
func mathInput(crop *image.Gray) (x []float32, height, width int, keys []bool) {
	p, w, h := pixels(crop)
	ink := inkPlane(cv.Image{W: w, H: h, Ch: 1, Pix: p}, false)
	b := make([]byte, len(ink.Pix))
	for i, v := range ink.Pix {
		b[i] = byte(float32(v * 255))
	}
	Ht := 80
	if float64(w)/float64(max(h, 1)) < 2.5 {
		Ht = 128
	}
	Wt, Ht2 := max(16, cv.Round(float64(w*Ht)/float64(h))), Ht
	if Wt > mathWidth {
		Ht2 = max(16, cv.Round(float64(Ht*mathWidth)/float64(Wt)))
		Wt = mathWidth
	}
	im := pillowResize(b, w, h, Wt, Ht2)
	W32 := (Wt + 31) / 32 * 32
	x = make([]float32, Ht*W32)
	top := (Ht - Ht2) / 2
	for y := range Ht2 {
		for c := range Wt {
			x[(y+top)*W32+c] = float32(im[y*Wt+c]) / 255
		}
	}
	keys = make([]bool, W32/8)
	for i := range (Wt + 7) / 8 {
		keys[i] = true
	}
	return x, Ht, W32, keys
}

var command = regexp.MustCompile(`\\[A-Za-z]+$`)

func detokenize(toks []string) string {
	var out []string
	for _, t := range toks {
		if len(out) > 0 && command.MatchString(out[len(out)-1]) && t != "" && isLetterRune([]rune(t)[0]) {
			out = append(out, " ")
		}
		out = append(out, t)
	}
	return strings.Join(out, "")
}

// read reads a formula crop: its LaTeX and the mean probability of the tokens,
// 0 when it never ends.
func (m *mathReader) read(crop *image.Gray) (string, float64, error) {
	x, h, w, keys := mathInput(crop)
	res, err := m.enc.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, 1, 1, h, w)})
	if err != nil {
		return "", 0, err
	}
	ck, cvals := res[m.enc.Outputs[0].Name], res[m.enc.Outputs[1].Name]
	mask := make([]float32, (h/8)*len(keys))
	for i := range mask {
		if !keys[i%len(keys)] {
			mask[i] = -1e4
		}
	}
	past := &onnx.Tensor{DType: onnx.Float32, Shape: []int{m.layers, 2, 1, m.heads, 0, m.dim / m.heads}, F: []float32{}}
	tok, sum, n := 1, 0.0, 0
	var toks, open []string // open: what still needs closing, innermost last
	done := false
	for t := range m.length {
		res, err := m.dec.Run(map[string]*onnx.Tensor{
			"tok": onnx.FromInts([]int64{int64(tok)}, 1, 1), "step": onnx.FromInts([]int64{int64(t)}, 1),
			"past": past, "ck": ck, "cv": cvals, "mmask": onnx.FromFloats(mask, 1, 1, 1, len(mask)),
		})
		if err != nil {
			return "", 0, err
		}
		logits := res[m.dec.Outputs[0].Name].AsFloat()
		past = res[m.dec.Outputs[1].Name]
		top := slices.Max(logits)
		p := make([]float64, len(logits))
		total := 0.0
		for i, v := range logits {
			p[i] = math.Exp(float64(v) - float64(top))
			total += p[i]
		}
		best, score := -1, -1.0
		for i := range p {
			p[i] /= total
			if p[i] > score && m.allowed(m.vocab[i], open) {
				best, score = i, p[i]
			}
		}
		tok = best
		sum += p[tok]
		n++
		if tok == 2 {
			done = true
			break
		}
		s := m.vocab[tok]
		toks = append(toks, s)
		switch {
		case s == "{":
			open = append(open, "}")
		case s == `\left`:
			open = append(open, `\right`)
		case s == "}" || s == `\right` || strings.HasPrefix(s, `\end{`):
			if len(open) > 0 {
				open = open[:len(open)-1]
			}
		case strings.HasPrefix(s, `\begin{`):
			open = append(open, `\end{`+s[len(`\begin{`):])
		}
	}
	if !done {
		return detokenize(toks), 0, nil // a repetition loop
	}
	for i := len(open) - 1; i >= 0; i-- {
		toks = append(toks, open[i])
		if open[i] == `\right` {
			toks = append(toks, ".")
		}
	}
	return detokenize(toks), sum / float64(max(n, 1)), nil
}

// allowed lets a closing token through only for the innermost open one.
func (m *mathReader) allowed(tok string, open []string) bool {
	if tok != "}" && tok != `\right` && !strings.HasPrefix(tok, `\end{`) {
		return true
	}
	return len(open) > 0 && open[len(open)-1] == tok
}

var (
	wrapper     = regexp.MustCompile(`\\(operatorname\*?|text|textrm|textit|textbf|mathrm|mathit|mathbf|mathsf|mathtt|mathfrak|mathcal|mathbb|boldsymbol|bm)\s*\{([^{}]*)\}`)
	strongMath  = regexp.MustCompile(`\\(frac|dfrac|sqrt|int|iint|oint|sum|prod|lim|begin)(?:$|[^A-Za-z0-9_])`)
	scripted    = regexp.MustCompile(`[_^]\s*\{[^{}]*\}`)
	anyCommand  = regexp.MustCompile(`\\[A-Za-z]+`)
	letterRun   = regexp.MustCompile(`[A-Za-z]+`)
	plainWrap   = regexp.MustCompile(`\\(text|mathrm|mathit|mathbf|operatorname)\s*\{([^{}]*)\}`)
	braces      = regexp.MustCompile(`[{}\s~]`)
	plainInline = regexp.MustCompile(`^(?:[A-Za-z]{2,}|\p{Nd}{1,4}([.,]\p{Nd}+)?|\(?[A-Za-z0-9]{1,3}[.)])$`)
)

// mathContent rejects a read that is really a line of words, which the reader
// writes as letters wrapped in text commands.
func mathContent(latex string) bool {
	if strongMath.MatchString(latex) {
		return true
	}
	s := latex
	for range 3 {
		s = wrapper.ReplaceAllString(s, " ${2} ")
	}
	s = scripted.ReplaceAllString(s, " ^ ")
	commands := anyCommand.MatchString(s)
	bare := anyCommand.ReplaceAllString(s, " ")
	letters, words, joined := 0, 0, 0
	for _, r := range letterRun.FindAllString(bare, -1) {
		letters += len(r)
		if len(r) >= 3 {
			words += len(r)
		}
		if len(r) >= 2 {
			joined += len(r)
		}
	}
	switch {
	case words >= 4 && float64(words) >= 0.5*float64(letters):
		return false
	case strings.ContainsAny(bare, "=<>+*/^_|") || commands:
		return true
	}
	return letters > 0 && float64(joined) < 0.7*float64(letters)
}

// inlinePlain reports a read not worth setting as a formula: a word, a number
// or a list marker.
func inlinePlain(latex string) bool {
	return plainInline.MatchString(braces.ReplaceAllString(plainWrap.ReplaceAllString(latex, "${2}"), ""))
}
