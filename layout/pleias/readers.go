package pleias

// Pleias-OCR's handwriting and maths readers and its LineNet line finder,
// ported from ocrformulas' R versions (handwriting.R, math.R). They stand
// on their own: the printed-page Engine does not route lines to them.

import (
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"sort"
	"strings"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Readers runs the handwriting and maths models found in one directory
// under their upstream file names. Models load on first use. It is safe for
// concurrent use.
type Readers struct {
	dir string

	mu     sync.Mutex
	models map[string]*onnx.Model
}

// NewReaders reads models from dir; each method needs only its own files.
func NewReaders(dir string) *Readers {
	return &Readers{dir: dir, models: map[string]*onnx.Model{}}
}

// Reading is one line read by a handwriting or maths model.
type Reading struct {
	Text       string
	Confidence float64
	Box        ocr.Rect // in the input image's pixels
	// Ended reports that the maths decoder finished its formula rather
	// than running out of steps; handwriting lines always end.
	Ended bool
}

func (r *Readers) model(file string) (*onnx.Model, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if m, ok := r.models[file]; ok {
		return m, nil
	}
	m, err := onnx.LoadFile(filepath.Join(r.dir, file))
	if err != nil {
		return nil, fmt.Errorf("pleias %s: %w", file, err)
	}
	r.models[file] = m
	return m, nil
}

// run feeds a model its inputs in order and returns outputs by name.
func (r *Readers) run(file string, in ...*onnx.Tensor) (map[string]*onnx.Tensor, error) {
	m, err := r.model(file)
	if err != nil {
		return nil, err
	}
	if len(in) != len(m.Inputs) {
		return nil, fmt.Errorf("pleias %s: %d inputs, model takes %d", file, len(in), len(m.Inputs))
	}
	feed := make(map[string]*onnx.Tensor, len(in))
	for i, t := range in {
		feed[m.Inputs[i].Name] = t
	}
	out, err := m.Run(feed)
	if err != nil {
		return nil, fmt.Errorf("pleias %s: %w", file, err)
	}
	return out, nil
}

func (r *Readers) json(file string, v any) error {
	b, err := os.ReadFile(filepath.Join(r.dir, file))
	if err != nil {
		return fmt.Errorf("pleias: %w", err)
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("pleias %s: %w", file, err)
	}
	return nil
}

// readerGray is the image composited on white, as rounded 8-bit luma with
// the weights the R readers use.
func readerGray(img image.Image) *gray {
	b := img.Bounds()
	g := newGray(b.Dx(), b.Dy())
	for y := 0; y < g.H; y++ {
		for x := 0; x < g.W; x++ {
			c := color.NRGBA64Model.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA64)
			a := float64(c.A) / 65535
			on := func(v uint16) float64 { return 1 - (1-float64(v)/65535)*a }
			g.Pix[y*g.W+x] = uint8(roundEven(255 * (.299*on(c.R) + .587*on(c.G) + .114*on(c.B))))
		}
	}
	return g
}

// lerpAt maps output index i of n onto a source of size m at pixel centres,
// replicating edges.
func lerpAt(i, n, m int) (lo, hi int, w float64) {
	u := math.Min(float64(m), math.Max(1, (float64(i)+0.5)*float64(m)/float64(n)+0.5))
	f := math.Floor(u)
	return int(f) - 1, int(math.Ceil(u)) - 1, u - f
}

// readerResize is R's hw_resize: bilinear at pixel centres, rows then
// columns, rounded once at the end.
func readerResize(g *gray, w, h int) *gray {
	tmp := make([]float64, g.W*h)
	for y := 0; y < h; y++ {
		lo, hi, f := lerpAt(y, h, g.H)
		for x := 0; x < g.W; x++ {
			tmp[y*g.W+x] = float64(g.at(x, lo))*(1-f) + float64(g.at(x, hi))*f
		}
	}
	out := newGray(w, h)
	for x := 0; x < w; x++ {
		lo, hi, f := lerpAt(x, w, g.W)
		for y := 0; y < h; y++ {
			out.Pix[y*w+x] = uint8(roundEven(tmp[y*g.W+lo]*(1-f) + tmp[y*g.W+hi]*f))
		}
	}
	return out
}

// quantile is R's default (type 7) quantile.
func quantile(v []uint8, p float64) float64 {
	s := slices.Clone(v)
	slices.Sort(s)
	h := float64(len(s)-1) * p
	lo := int(h)
	hi := min(lo+1, len(s)-1)
	return float64(s[lo]) + (h-float64(lo))*(float64(s[hi])-float64(s[lo]))
}

// inkTensor is [1,1,rows,cols] holding 1-v/255 of g in the top left, the
// rest zero.
func inkTensor(g *gray, cols int) *onnx.Tensor {
	x := onnx.NewFloat(1, 1, g.H, cols)
	for y := 0; y < g.H; y++ {
		for i := 0; i < g.W; i++ {
			x.F[y*cols+i] = float32(1 - float64(g.at(i, y))/255)
		}
	}
	return x
}

var latexCommand = regexp.MustCompile(`^\\[a-zA-Z]+$`)

func startsLetter(s string) bool {
	return s != "" && (s[0]|0x20) >= 'a' && (s[0]|0x20) <= 'z'
}

// handDecode is greedy CTC over T frames of nc logits: class 0 is blank,
// class 1 is empty, class c is chars[c-2]. Confidence is the mean softmax
// maximum over all frames.
func handDecode(logits []float32, nc, T int, chars []string) (string, float64, error) {
	var out []string
	sum, prev := 0.0, -1
	for t := 0; t < T; t++ {
		row := logits[t*nc : (t+1)*nc]
		best := argmaxRow(row)
		den := 0.0
		for _, v := range row {
			den += math.Exp(float64(v) - float64(row[best]))
		}
		sum += 1 / den
		if best != prev && best != 0 {
			token := ""
			if best > 1 {
				if best-2 >= len(chars) {
					return "", 0, fmt.Errorf("pleias: class %d beyond a vocabulary of %d", best, len(chars))
				}
				token = chars[best-2]
			}
			if len(out) > 0 && latexCommand.MatchString(out[len(out)-1]) && startsLetter(token) {
				out = append(out, " ")
			}
			out = append(out, token)
		}
		prev = best
	}
	conf := 0.0
	if T > 0 {
		conf = sum / float64(T)
	}
	return strings.TrimSpace(strings.Join(out, "")), conf, nil
}

func argmaxRow(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func (r *Readers) handLine(g *gray) (Reading, error) {
	res := Reading{Box: ocr.Rect{X1: float64(g.W), Y1: float64(g.H)}, Ended: true}
	var vocabs map[string][]string
	if err := r.json("vocabs.json", &vocabs); err != nil {
		return res, err
	}
	w := g.W
	out, err := r.run("rec_hw_latin.onnx", inkTensor(g, (w+3)/4*4), onnx.FromInts([]int64{int64(w)}, 1))
	if err != nil {
		return res, err
	}
	lg, ln := out["lg"], out["ln"]
	if lg == nil || ln == nil || len(lg.Shape) != 3 || len(ln.I) != 1 || int(ln.I[0]) > lg.Shape[1] {
		return res, errors.New("pleias: handwriting reader output has an unexpected shape")
	}
	res.Text, res.Confidence, err = handDecode(lg.F, lg.Shape[2], int(ln.I[0]), vocabs["hw_latin"])
	return res, err
}

// HandwritingLine reads a prepared crop of Latin handwriting: 64 px high,
// 8 to 4096 px wide, dark on light.
func (r *Readers) HandwritingLine(img image.Image) (Reading, error) {
	b := img.Bounds()
	if b.Dy() != 64 || b.Dx() < 8 || b.Dx() > 4096 {
		return Reading{}, fmt.Errorf("supply a 64 px high handwriting crop, 8 to 4096 px wide (got %dx%d)", b.Dx(), b.Dy())
	}
	return r.handLine(readerGray(img))
}

// HandwritingPage finds lines with LineNet and reads each as Latin
// handwriting, top to bottom.
func (r *Readers) HandwritingPage(img image.Image) ([]Reading, error) {
	g := readerGray(img)
	if g.W == 0 || g.H == 0 {
		return nil, nil
	}
	boxes, err := r.lineBoxes(g)
	if err != nil {
		return nil, err
	}
	var out []Reading
	for _, b := range boxes {
		x0, y0 := roundEven(b.X0), roundEven(b.Y0)
		x1, y1 := roundEven(b.X1), roundEven(b.Y1)
		pad := roundEven(.09 * float64(y1-y0))
		crop := newGray(x1-x0+2*pad, y1-y0+2*pad)
		for y := 0; y < crop.H; y++ {
			sy := y0 + min(y1-y0-1, max(0, y-pad))
			for x := 0; x < crop.W; x++ {
				crop.Pix[y*crop.W+x] = g.at(x0+min(x1-x0-1, max(0, x-pad)), sy)
			}
		}
		w := min(4096, max(8, roundEven(float64(crop.W)*64/float64(crop.H))))
		line, err := r.handLine(readerResize(crop, w, 64))
		if err != nil {
			return nil, err
		}
		line.Box = ocr.Rect{X0: float64(x0), Y0: float64(y0), X1: float64(x1), Y1: float64(y1)}
		out = append(out, line)
	}
	sort.SliceStable(out, func(a, b int) bool {
		p, q := out[a].Box, out[b].Box
		if p.Y0 != q.Y0 {
			return p.Y0 < q.Y0
		}
		return p.X0 < q.X0
	})
	return out, nil
}

// lineBoxes runs LineNet on the page at 1600 px and boxes its line cores.
func (r *Readers) lineBoxes(g *gray) ([]ocr.Rect, error) {
	scale := 1600 / float64(max(g.W, g.H))
	s := readerResize(g, max(1, roundEven(float64(g.W)*scale)), max(1, roundEven(float64(g.H)*scale)))
	lo, hi := quantile(s.Pix, .005), quantile(s.Pix, .8)
	rows, cols := (s.H+31)/32*32, (s.W+31)/32*32
	x := onnx.NewFloat(1, 1, rows, cols)
	for y := 0; y < s.H; y++ {
		for i := 0; i < s.W; i++ {
			x.F[y*cols+i] = float32(math.Max(0, math.Min(1, (hi-float64(s.at(i, y)))/math.Max(30, hi-lo))))
		}
	}
	out, err := r.run("linenet_v4.onnx", x)
	if err != nil {
		return nil, err
	}
	core := out["core"]
	if core == nil || len(core.Shape) != 4 {
		return nil, errors.New("pleias: linenet output has an unexpected shape")
	}
	h, w := core.Shape[2], core.Shape[3]
	var boxes []ocr.Rect
	for _, c := range rowRuns(core.F[:h*w], w, h) {
		if b, ok := coreBox(c, scale, g.W, g.H); ok {
			boxes = append(boxes, b)
		}
	}
	return boxes, nil
}

// span is one horizontal run of positive pixels, x1 exclusive.
type span struct{ y, x0, x1 int }

// rowRuns groups the positive runs of a w x h map that touch, diagonals
// included.
func rowRuns(v []float32, w, h int) [][]span {
	var spans []span
	var parent []int
	find := func(i int) int {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	prev := 0 // index of the previous row's first span
	for y := 0; y < h; y++ {
		first := len(spans)
		for x := 0; x < w; x++ {
			if v[y*w+x] <= 0 {
				continue
			}
			x0 := x
			for x < w && v[y*w+x] > 0 {
				x++
			}
			i := len(spans)
			spans, parent = append(spans, span{y, x0, x}), append(parent, i)
			for j := prev; j < first; j++ {
				if spans[j].y == y-1 && spans[j].x0 <= x && spans[j].x1 >= x0 {
					a, b := find(i), find(j)
					parent[max(a, b)] = min(a, b)
				}
			}
		}
		prev = first
	}
	groups := map[int]int{}
	var out [][]span
	for i, s := range spans {
		root := find(i)
		k, ok := groups[root]
		if !ok {
			k = len(out)
			groups[root], out = k, append(out, nil)
		}
		out[k] = append(out[k], s)
	}
	return out
}

// coreBox turns one line core (on the half-resolution map) into a box on
// the page: it follows the core's centre line and pads by its pitch.
func coreBox(c []span, scale float64, W, H int) (ocr.Rect, bool) {
	left, right, total := c[0].x0, c[0].x1, 0
	for _, s := range c {
		left, right = min(left, s.x0), max(right, s.x1)
		total += s.x1 - s.x0
	}
	w := right - left
	if w < 6 || total < 12 {
		return ocr.Rect{}, false
	}
	perCol := make([]int, w)
	for _, s := range c {
		for x := s.x0; x < s.x1; x++ {
			perCol[x-left]++
		}
	}
	sorted := slices.Clone(perCol)
	slices.Sort(sorted)
	median := float64(sorted[(w-1)/2]+sorted[w/2]) / 2
	pitch := math.Max(2, median/.44)
	step := max(1, int(pitch/2))
	sum, n := make([]float64, (w-1)/step+1), make([]int, (w-1)/step+1)
	for _, s := range c {
		for x := s.x0; x < s.x1; x++ {
			k := (x - left) / step
			sum[k] += float64(s.y)
			n[k]++
		}
	}
	var pos, centre []float64
	for k := range sum {
		if n[k] > 0 {
			pos = append(pos, (float64(k)+.5)*float64(step))
			centre = append(centre, sum[k]/float64(n[k]))
		}
	}
	lo, hi := centre[0], centre[0]
	if len(pos) > 1 {
		lo, hi = math.Inf(1), math.Inf(-1)
		from, to := -.15*pitch, float64(w)+.15*pitch
		for i := range 24 {
			y := interp(pos, centre, from+(to-from)*float64(i)/23)
			lo, hi = math.Min(lo, y), math.Max(hi, y)
		}
	}
	clip := func(v float64, limit int) float64 {
		return math.Max(0, math.Min(float64(limit), v*2/scale))
	}
	b := ocr.Rect{
		X0: clip(float64(left)-.15*pitch, W), Y0: clip(lo-.6*pitch, H),
		X1: clip(float64(right)+.15*pitch, W), Y1: clip(hi+.55*pitch, H),
	}
	return b, b.X1-b.X0 >= 4 && b.Y1-b.Y0 >= 4
}

// interp is linear interpolation over ascending xs, held flat at the ends.
func interp(xs, ys []float64, x float64) float64 {
	i := sort.SearchFloat64s(xs, x)
	switch {
	case i == 0:
		return ys[0]
	case i == len(xs):
		return ys[len(ys)-1]
	}
	f := (x - xs[i-1]) / (xs[i] - xs[i-1])
	return ys[i-1] + f*(ys[i]-ys[i-1])
}

// mathParts expands the BPE merges: each [a, b, c] makes token c from a and
// b, in order.
func mathParts(base []string, merges [][]int) ([][]string, error) {
	parts := make([][]string, len(base), len(base)+len(merges))
	for i, s := range base {
		parts[i] = []string{s}
	}
	for _, m := range merges {
		if len(m) != 3 || m[2] != len(parts) || m[0] < 0 || m[0] >= len(parts) || m[1] < 0 || m[1] >= len(parts) {
			return nil, fmt.Errorf("pleias: bad vocabulary merge %v", m)
		}
		parts = append(parts, append(slices.Clone(parts[m[0]]), parts[m[1]]...))
	}
	return parts, nil
}

var mathClosers = []string{"}1", ")1", "]1", `\right)1`, `\right]1`, `\right}1`, `\right|1`}

// mathText joins the decoded tokens into LaTeX. Ids up to 3 are special.
func mathText(ids []int, parts [][]string) string {
	var out, seg []string
	math, intext := false, false
	for _, id := range ids {
		if id <= 3 || id >= len(parts) {
			continue
		}
		for _, t := range parts[id] {
			if t == `\cont` {
				continue
			}
			if slices.Contains(mathClosers, t) {
				t = strings.TrimSuffix(t, "1")
			}
			if t == "$" || t == "$$" {
				out = append(append(out, seg...), t)
				seg, math, intext = nil, !math, false
				continue
			}
			dst := &out
			if math {
				dst = &seg
			}
			if !intext && len(*dst) > 0 && latexCommand.MatchString((*dst)[len(*dst)-1]) && startsLetter(t) {
				*dst = append(*dst, " ")
			}
			if math && t == `\text{` {
				intext = true
			}
			if t == "}" {
				intext = false
			}
			if t == "\u2423" {
				t = " "
			}
			*dst = append(*dst, t)
		}
	}
	return strings.Join(out, "")
}

// MathLine reads a prepared formula crop: 96 px high, 16 to 2048 px wide,
// dark on light. Text is LaTeX.
func (r *Readers) MathLine(img image.Image) (Reading, error) {
	b := img.Bounds()
	if b.Dy() != 96 || b.Dx() < 16 || b.Dx() > 2048 {
		return Reading{}, fmt.Errorf("supply a 96 px high formula crop, 16 to 2048 px wide (got %dx%d)", b.Dx(), b.Dy())
	}
	g := readerGray(img)
	res := Reading{Box: ocr.Rect{X1: float64(g.W), Y1: float64(g.H)}}
	var cfg struct {
		Layers int `json:"dec_layers"`
		Heads  int `json:"heads"`
		D      int `json:"d"`
		MaxLen int `json:"max_len"`
	}
	if err := r.json("math1d_v2_config.json", &cfg); err != nil {
		return res, err
	}
	var vocab struct {
		Base   []string `json:"base_itos"`
		Merges [][]int  `json:"merges"`
		Itos   []string `json:"itos"`
	}
	if err := r.json("math1d_v2_vocab.json", &vocab); err != nil {
		return res, err
	}
	parts, err := mathParts(vocab.Base, vocab.Merges)
	if err != nil {
		return res, err
	}
	if cfg.Heads < 1 || cfg.Layers < 1 {
		return res, errors.New("pleias: bad maths config")
	}
	mem, err := r.run("math1d_v2_enc.onnx", inkTensor(g, (g.W+7)/8*8), onnx.FromInts([]int64{int64(g.W)}, 1))
	if err != nil {
		return res, err
	}
	if mem["ck"] == nil || mem["cv"] == nil || mem["cmask"] == nil {
		return res, errors.New("pleias: maths encoder outputs are missing")
	}
	sk := onnx.NewFloat(cfg.Layers, 1, cfg.Heads, 0, cfg.D/cfg.Heads)
	sv := onnx.NewFloat(cfg.Layers, 1, cfg.Heads, 0, cfg.D/cfg.Heads)
	cont := slices.Index(vocab.Itos, `\cont`)
	token, sum := 1, 0.0
	var ids []int
	for step := range cfg.MaxLen {
		z, err := r.run("math1d_v2_dec_step_kv.onnx", onnx.FromInts([]int64{int64(token)}, 1),
			onnx.FromInts([]int64{int64(step)}, 1), sk, sv, mem["ck"], mem["cv"], mem["cmask"])
		if err != nil {
			return res, err
		}
		if z["logits"] == nil || z["nsk"] == nil || z["nsv"] == nil {
			return res, errors.New("pleias: maths decoder outputs are missing")
		}
		sk, sv = z["nsk"], z["nsv"]
		logits := slices.Clone(z["logits"].F)
		if step == 0 && cont >= 0 && cont < len(logits) {
			logits[cont] = float32(math.Inf(-1)) // a formula cannot open with \cont
		}
		token = argmaxRow(logits)
		if token == 2 {
			break
		}
		den := 0.0
		for _, v := range logits {
			den += math.Exp(float64(v) - float64(logits[token]))
		}
		ids = append(ids, token)
		sum += 1 / den
	}
	res.Ended = token == 2
	if len(ids) > 0 {
		res.Confidence = sum / float64(len(ids))
	}
	res.Text = mathText(ids, parts)
	return res, nil
}
