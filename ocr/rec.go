package ocr

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Recognizer reads text from cropped line images with any CTC recognition
// model: PaddleOCR (SVTR), CRNN (docTR, EasyOCR, OpenCV) and the like. Input
// layout, size and channels come from the model; output layout, the CTC
// blank and whether scores need a softmax are found by one probe run.
type Recognizer struct {
	model   *onnx.Model
	feed    *feeder
	height  int
	width   int  // fixed input width, 0 when dynamic
	stretch bool // fixed width: stretch crops instead of keeping their aspect
	words   bool // split lines into words first (word-level models)
	classes []string
	blank   int
	tnc     bool // output is [T, N, C]
	nct     bool // output is [N, C, T]
	softmax bool
	out     string // the sequence output
	lenOut  string // optional int64 [N] output: valid time steps per item
	widths  string // optional int64 [N] input: valid width per item
	batch   int
	workers int
	info    RecInfo
}

// RecInfo describes what auto-detection decided, for display.
type RecInfo struct {
	Input   string `json:"input"`   // e.g. "NCHW 3×48×?"
	Output  string `json:"output"`  // e.g. "[N,T,C] 438 classes"
	Vocab   string `json:"vocab"`   // where the characters came from
	Chars   int    `json:"chars"`   // vocabulary size, without blank
	Blank   string `json:"blank"`   // first or last
	Norm    string `json:"norm"`    // normalisation used
	Color   string `json:"color"`   // bgr, rgb or gray
	Words   bool   `json:"words"`   // word-by-word recognition
	Softmax bool   `json:"softmax"` // scores were logits
	Resize  string `json:"resize"`  // pad or stretch (fixed-width inputs)
	// Calibrated says which input settings reading rendered test words
	// chose, when the model left them open.
	Calibrated string `json:"calibrated,omitempty"`
}

func nz(s, def string) string {
	if auto(s) {
		return def
	}
	return s
}

// RecOptions configures recognition.
type RecOptions struct {
	Height  int // model input height (default: from model, else 48)
	Batch   int // crops per inference batch (default 6)
	Workers int // concurrent batches (default 2)
	// PreferNorm breaks near-ties in calibration: the normalisation the
	// detector shipped with this recogniser needed, as models released
	// together share their pixel convention.
	PreferNorm string
}

// LoadDict parses a PaddleOCR dictionary and returns classes with the CTC
// blank first and a trailing space class (use_space_char).
func LoadDict(data []byte) []string {
	return append(append([]string{""}, LoadDictLines(data)...), " ")
}

// RecSource is everything a recognizer can learn its vocabulary and
// preprocessing from.
type RecSource struct {
	Vocab  []string    // from a dictionary file; nil to use Config or metadata
	Config ModelConfig // from config.json / a YAML card
}

// NewRecognizer prepares a recognizer, probing the model once.
func NewRecognizer(m *onnx.Model, src RecSource, a Adapter, opts RecOptions) (*Recognizer, error) {
	nhwc, ch, h, w, err := inputLayout(m)
	if err != nil {
		return nil, fmt.Errorf("recognition model: %w", err)
	}
	if opts.Height > 0 {
		h = opts.Height
	}
	if h <= 0 && len(src.Config.InputShape) == 3 {
		h = src.Config.InputShape[1]
	}
	if h <= 0 {
		h = 48
	}
	if opts.Batch == 0 {
		opts.Batch = 6
	}
	if opts.Workers == 0 {
		opts.Workers = 2
	}
	vocab, vsrc := src.Vocab, "dictionary file"
	if len(vocab) == 0 {
		vocab, vsrc = src.Config.Vocab, nz(src.Config.Source, "config file")
	}
	if len(vocab) == 0 {
		mc := metadataConfig(m.Metadata)
		vocab, vsrc = mc.Vocab, mc.Source
	}
	if len(vocab) == 0 {
		return nil, fmt.Errorf("recognition model: no character list: give a dictionary file (one character per line, or every character on one line; -dict on the command line), or a config with a \"vocab\"")
	}
	r := &Recognizer{model: m, height: h, width: w, batch: opts.Batch, workers: opts.Workers}
	r.info.Vocab, r.info.Chars = vsrc, len(vocab)
	if err := r.extraInputs(); err != nil {
		return nil, err
	}

	// Probe with a blank crop: output layout, class count, logits or
	// probabilities, and which class the model uses for "nothing".
	pw := w
	if pw <= 0 {
		pw = 4 * h
	}
	probeFeed := &feeder{nhwc: nhwc, ch: ch, mean: [3]float32{0.5, 0.5, 0.5}, std: [3]float32{0.5, 0.5, 0.5}}
	if ch == 0 {
		probeFeed.ch = 3
	}
	white := &RGB{W: pw, H: h, Pix: make([]uint8, pw*h*3)}
	for i := range white.Pix {
		white.Pix[i] = 255
	}
	// the probe's normalisation is refined below; any sensible one finds the layout
	x := probeFeed.tensor(1, h, pw)
	probeFeed.put(x, 0, white, h, pw)
	out, err := m.Run(r.feeds(x, []int{pw}))
	if err != nil {
		return nil, fmt.Errorf("recognition model: probe run: %w", err)
	}
	V := len(vocab)
	pred := r.pickOutputs(out, V)
	if pred == nil {
		return nil, fmt.Errorf("recognition model: expected a [N,T,C] sequence output (CTC), got %v: not a CTC text recogniser (encoder-decoder models such as TrOCR are not supported)", shapeOf(out[m.Outputs[0].Name]))
	}
	s := pred.Shape
	fits := func(c int) bool { return c >= V && c <= V+2 }
	var T, C int
	switch {
	case s[0] == 1 && fits(s[2]):
		T, C = s[1], s[2]
	case s[1] == 1 && fits(s[2]):
		T, C, r.tnc = s[0], s[2], true
	case s[0] == 1 && fits(s[1]):
		T, C, r.nct = s[2], s[1], true
	default:
		return nil, fmt.Errorf("recognition model: output %v does not match the %d-character vocabulary (%s): wrong dictionary for this model?", s, V, vsrc)
	}
	layout := "[N,T,C]"
	if r.tnc {
		layout = "[T,N,C]"
	} else if r.nct {
		layout = "[N,C,T]"
	}
	r.info.Output = fmt.Sprintf("%s %d classes", layout, C)
	rows := make([][]float32, T)
	for t := 0; t < T; t++ {
		rows[t] = r.row(pred, 0, t, T, C)
	}
	r.softmax = !probabilities(rows)
	r.info.Softmax = r.softmax
	// which class dominates a blank crop
	mean := make([]float64, C)
	for _, row := range rows {
		p := row
		if r.softmax {
			p = softmaxCopy(row)
		}
		for c, v := range p {
			mean[c] += float64(v)
		}
	}
	argmax := 0
	for c := range mean {
		if mean[c] > mean[argmax] {
			argmax = c
		}
	}
	blankLast := false
	switch a.Blank {
	case "first":
	case "last":
		blankLast = true
	default:
		blankLast = argmax == C-1 && C != V+2
	}
	inVocab := map[string]bool{}
	for _, c := range vocab {
		inVocab[c] = true
	}
	// Two extra classes: PaddleOCR's blank + characters + space, or, when
	// the vocabulary already has a space, blank + a no-output separator +
	// characters (Pleias-OCR). Calibration checks the choice below.
	sepLayout := C == V+2 && inVocab[" "] && !blankLast
	var altClasses []string
	switch {
	case sepLayout:
		r.classes = append([]string{"", ""}, vocab...)
		altClasses = append(append([]string{""}, vocab...), " ")
	case C == V+2: // PaddleOCR: blank, characters, space
		r.classes = append(append([]string{""}, vocab...), " ")
		if blankLast {
			r.classes = append(append(append([]string{}, vocab...), " "), "")
		}
	case C == V+1 && blankLast: // docTR
		r.classes = append(append([]string{}, vocab...), "")
	case C == V+1:
		r.classes = append([]string{""}, vocab...)
	default: // the vocabulary already holds a blank token
		r.classes = append([]string{}, vocab...)
		if isBlankToken(vocab[V-1]) && !isBlankToken(vocab[0]) {
			blankLast = true
		}
		if blankLast {
			r.classes[V-1] = ""
		} else {
			r.classes[0] = ""
		}
	}
	if blankLast {
		r.blank, r.info.Blank = len(r.classes)-1, "last"
	} else {
		r.info.Blank = "first"
	}

	// Paddle-convention models (blank + characters + space) read BGR with
	// (x/255-0.5)/0.5; others default to RGB with the same scaling unless
	// their config says otherwise.
	paddle := C == V+2 && !sepLayout
	r.feed, err = newFeeder(m, a, src.Config, "paddle", paddle)
	if err != nil {
		return nil, fmt.Errorf("recognition model: %w", err)
	}
	r.info.Color = map[bool]string{true: "bgr", false: "rgb"}[r.feed.bgr]
	if r.feed.ch == 1 {
		r.info.Color = "gray"
	}
	r.info.Norm = a.Norm
	if auto(a.Norm) {
		r.info.Norm = "paddle"
		if len(src.Config.Mean) > 0 {
			r.info.Norm = "config"
		}
	}
	hasSpace := false
	for _, c := range r.classes {
		if c == " " {
			hasSpace = true
		}
	}
	switch a.Words {
	case "on":
		r.words = true
	case "off":
	default:
		r.words = !hasSpace // a model that cannot output spaces reads words
	}
	r.info.Words = r.words
	r.stretch = a.Resize == "stretch" && w > 0
	// Settle what the model leaves open by reading rendered words. PaddleOCR
	// models (blank + characters + space) follow a known convention.
	if !paddle && (auto(a.Norm) || auto(a.Color) || (auto(a.Resize) && w > 0)) {
		layouts := [][]string{r.classes}
		if altClasses != nil {
			layouts = append(layouts, altClasses)
		}
		if best, score, ok := r.calibrate(a, src.Config, inVocab, layouts, opts.PreferNorm); ok {
			if f, err := newFeeder(m, best, src.Config, "paddle", false); err == nil {
				r.feed, r.stretch = f, best.Resize == "stretch" && w > 0
				r.info.Norm, r.info.Color = nz(best.Norm, "config"), map[bool]string{true: "bgr", false: "rgb"}[f.bgr]
				if f.ch == 1 {
					r.info.Color = "gray"
				}
				r.info.Calibrated = fmt.Sprintf("%s, %s, %s (%.0f%% on test words)", r.info.Norm, r.info.Color, nz(best.Resize, "pad"), score*100)
			}
		}
	}
	r.info.Resize = "pad"
	if r.stretch {
		r.info.Resize = "stretch"
	}
	dim := func(v int) string {
		if v <= 0 {
			return "?"
		}
		return fmt.Sprint(v)
	}
	lay := "NCHW"
	if nhwc {
		lay = "NHWC"
	}
	r.info.Input = fmt.Sprintf("%s %d×%s×%s", lay, r.feed.ch, dim(h), dim(w))
	return r, nil
}

// Info reports what the recognizer detected about its model.
func (r *Recognizer) Info() RecInfo { return r.info }

func shapeOf(t *onnx.Tensor) any {
	if t == nil {
		return "nothing"
	}
	return t.Shape
}

var blankTokens = map[string]bool{"": true, "blank": true, "<blank>": true, "[blank]": true, "<pad>": true, "[pad]": true, "[ctcblank]": true, "<ctc>": true, "-": false}

func isBlankToken(s string) bool { return blankTokens[strings.ToLower(s)] }

// row returns the class scores of item n at time t.
func (r *Recognizer) row(pred *onnx.Tensor, n, t, T, C int) []float32 {
	switch {
	case r.tnc:
		N := pred.Shape[1]
		return pred.F[(t*N+n)*C:][:C]
	case r.nct:
		out := make([]float32, C)
		for c := 0; c < C; c++ {
			out[c] = pred.F[(n*C+c)*T+t]
		}
		return out
	}
	return pred.F[(n*T+t)*C:][:C]
}

// probabilities reports whether rows already look like softmax output.
func probabilities(rows [][]float32) bool {
	for _, row := range rows {
		sum := 0.0
		for _, v := range row {
			if v < -1e-4 || v > 1+1e-4 {
				return false
			}
			sum += float64(v)
		}
		if math.Abs(sum-1) > 0.02 {
			return false
		}
	}
	return true
}

func softmaxCopy(row []float32) []float32 {
	out := make([]float32, len(row))
	mx := row[0]
	for _, v := range row {
		mx = max(mx, v)
	}
	var sum float64
	for i, v := range row {
		e := math.Exp(float64(v - mx))
		out[i] = float32(e)
		sum += e
	}
	for i := range out {
		out[i] = float32(float64(out[i]) / sum)
	}
	return out
}

// RecResult is the text recognised from one crop.
type RecResult struct {
	Text       string
	Confidence float32
	// CharPos holds, per output rune, the horizontal centre of the character
	// as a fraction [0,1] of the crop width.
	CharPos []float64
}

// unit is one image the model reads: a whole line, or one word of it.
type unit struct {
	img       *RGB
	crop      int
	x0, wfrac float64 // position within the crop, as fractions of its width
	ratio     float64
	joined    bool // continues the previous unit's word: no space between
}

// Recognize processes crops (any order) and returns results in input order.
func (r *Recognizer) Recognize(crops []*RGB) ([]RecResult, error) {
	var units []unit
	for i, c := range crops {
		if c.W == 0 || c.H == 0 {
			continue
		}
		if r.words {
			for _, word := range segmentWords(c) {
				pieces := [][2]int{word}
				if r.width > 0 {
					pieces = splitLong(c, word[0], word[1], 1.25*float64(r.width)/float64(r.height))
				}
				for k, sp := range pieces {
					w := sp[1] - sp[0]
					units = append(units, unit{img: c.cropX(sp[0], sp[1]), crop: i, x0: float64(sp[0]) / float64(c.W), wfrac: float64(w) / float64(c.W), joined: k > 0})
				}
			}
			continue
		}
		units = append(units, unit{img: c, crop: i, x0: 0, wfrac: 1})
	}
	for k := range units {
		units[k].ratio = float64(units[k].img.W) / float64(units[k].img.H)
	}
	res, err := r.recognizeUnits(units)
	if err != nil {
		return nil, err
	}
	// merge words back into lines
	out := make([]RecResult, len(crops))
	confW := make([]float64, len(crops))
	for k, u := range units {
		ur := res[k]
		if ur.Text == "" {
			continue
		}
		o := &out[u.crop]
		if o.Text != "" && !u.joined {
			o.Text += " "
			o.CharPos = append(o.CharPos, u.x0)
		}
		o.Text += ur.Text
		for _, p := range ur.CharPos {
			o.CharPos = append(o.CharPos, u.x0+p*u.wfrac)
		}
		n := float64(len([]rune(ur.Text)))
		o.Confidence += ur.Confidence * float32(n)
		confW[u.crop] += n
	}
	for i := range out {
		if confW[i] > 0 {
			out[i].Confidence /= float32(confW[i])
		}
	}
	return out, nil
}

func (r *Recognizer) recognizeUnits(units []unit) ([]RecResult, error) {
	res := make([]RecResult, len(units))
	order := make([]int, len(units))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool { return units[order[a]].ratio < units[order[b]].ratio })
	var batches [][]int
	for i := 0; i < len(order); i += r.batch {
		batches = append(batches, order[i:min(i+r.batch, len(order))])
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	sem := make(chan struct{}, r.workers)
	for _, b := range batches {
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			out, err := r.runBatch(units, b)
			mu.Lock()
			defer mu.Unlock()
			if err != nil {
				if firstErr == nil {
					firstErr = err
				}
				return
			}
			for k, i := range b {
				res[i] = out[k]
			}
		}()
	}
	wg.Wait()
	return res, firstErr
}

func (r *Recognizer) runBatch(units []unit, idx []int) ([]RecResult, error) {
	H := r.height
	W := r.width
	if W <= 0 {
		maxRatio := 320.0 / 48.0
		for _, i := range idx {
			maxRatio = math.Max(maxRatio, units[i].ratio)
		}
		W = (int(float64(H)*maxRatio) + 3) / 4 * 4
	}
	x := r.feed.tensor(len(idx), H, W)
	widths := make([]int, len(idx))
	for k, i := range idx {
		c := units[i].img
		rw := max(1, min(W, int(math.Ceil(float64(H)*float64(c.W)/float64(c.H)))))
		if r.stretch {
			rw = W
		}
		widths[k] = rw
		small := c.Resize(rw, H)
		if r.width > 0 && rw < W {
			// fixed-size input: pad with the crop's own background
			small = small.padRight(W)
		}
		r.feed.put(x, k, small, H, W)
	}
	out, err := r.model.Run(r.feeds(x, widths))
	if err != nil {
		return nil, err
	}
	pred := out[r.out]
	var T, C int
	switch {
	case r.tnc:
		T, C = pred.Shape[0], pred.Shape[2]
	case r.nct:
		T, C = pred.Shape[2], pred.Shape[1]
	default:
		T, C = pred.Shape[1], pred.Shape[2]
	}
	results := make([]RecResult, len(idx))
	lens := out[r.lenOut]
	for k := range idx {
		valid := T
		scale := float64(W) / float64(widths[k])
		if lens != nil && k < len(lens.I) && int(lens.I[k]) > 0 && int(lens.I[k]) < T {
			// frames past the item's valid length are padding
			scale *= float64(lens.I[k]) / float64(T)
			valid = int(lens.I[k])
		}
		rows := make([][]float32, valid)
		for t := 0; t < valid; t++ {
			row := r.row(pred, k, t, T, C)
			if r.softmax {
				row = softmaxCopy(row)
			}
			rows[t] = row
		}
		results[k] = r.ctcDecode(rows, scale)
	}
	return results, nil
}

func (r *Recognizer) ctcDecode(rows [][]float32, widthScale float64) RecResult {
	var sb strings.Builder
	var confSum float64
	var n int
	var pos []float64
	prev := -1
	T := len(rows)
	for t, row := range rows {
		best, bi := row[0], 0
		for c := 1; c < len(row); c++ {
			if row[c] > best {
				best, bi = row[c], c
			}
		}
		if bi != r.blank && bi != prev && bi < len(r.classes) && r.classes[bi] != "" {
			s := r.classes[bi]
			sb.WriteString(s)
			confSum += float64(best)
			n++
			frac := (float64(t) + 0.5) / float64(T) * widthScale
			for range []rune(s) {
				pos = append(pos, math.Min(1, frac))
			}
		}
		prev = bi
	}
	res := RecResult{Text: sb.String(), CharPos: pos}
	if n > 0 {
		res.Confidence = float32(confSum / float64(n))
	}
	return res
}

// extraInputs accepts models with a second input holding each item's valid
// width (int64 [N]), as recognisers that mask padding take.
func (r *Recognizer) extraInputs() error {
	for _, in := range r.model.Inputs[1:] {
		if in.ElemType != 7 || len(in.Dims) != 1 { // 7: ONNX INT64
			return fmt.Errorf("recognition model: input %q %s is not one ocrkit knows how to fill: only an image and an int64 [N] width input are supported", in.Name, in.ShapeString())
		}
		if r.widths != "" {
			return fmt.Errorf("recognition model: more than one width input (%q, %q)", r.widths, in.Name)
		}
		r.widths = in.Name
	}
	return nil
}

// feeds builds the model inputs: the image batch, plus valid widths.
func (r *Recognizer) feeds(x *onnx.Tensor, widths []int) map[string]*onnx.Tensor {
	f := map[string]*onnx.Tensor{r.model.Inputs[0].Name: x}
	if r.widths != "" {
		w := make([]int64, len(widths))
		for i, v := range widths {
			w[i] = int64(v)
		}
		f[r.widths] = onnx.FromInts(w, len(w))
	}
	return f
}

// pickOutputs finds the CTC sequence output (rank 3, a class axis that fits
// the vocabulary) and an optional int64 [N] length output.
func (r *Recognizer) pickOutputs(out map[string]*onnx.Tensor, V int) *onnx.Tensor {
	fits := func(c int) bool { return c >= V && c <= V+2 }
	var pred *onnx.Tensor
	for _, o := range r.model.Outputs {
		t := out[o.Name]
		if t == nil {
			continue
		}
		switch {
		case t.DType == onnx.Float32 && t.Rank() == 3 && pred == nil:
			if fits(t.Shape[2]) || fits(t.Shape[1]) || o.Name == r.model.Outputs[0].Name {
				pred, r.out = t, o.Name
			}
		case t.DType == onnx.Int64 && t.Rank() == 1 && r.lenOut == "":
			r.lenOut = o.Name
		}
	}
	return pred
}
