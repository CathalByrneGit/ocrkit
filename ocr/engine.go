// Package ocr implements a two-stage text detection and recognition
// pipeline on top of the pure-Go ONNX runtime. It runs PaddleOCR models and
// other segmentation detectors and CTC recognisers (CRNN, SVTR), adapting
// to each model's input and output layout.
package ocr

import (
	"errors"
	"fmt"
	"image"
	"strings"
	"time"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Word is a whitespace-delimited token with an estimated box.
type Word struct {
	Text string `json:"text"`
	BBox Rect   `json:"bbox"`
}

// Line is one recognised text line.
type Line struct {
	Text       string  `json:"text"`
	Confidence float32 `json:"confidence"`
	Box        Quad    `json:"box"`
	BBox       Rect    `json:"bbox"`
	DetScore   float32 `json:"det_score"`
	Words      []Word  `json:"words,omitempty"`
}

// Timing reports per-stage durations.
type Timing struct {
	Detect    time.Duration `json:"detect_ns"`
	Recognize time.Duration `json:"recognize_ns"`
	Total     time.Duration `json:"total_ns"`
}

// Result is the OCR output for one image.
type Result struct {
	Width  int    `json:"width"`
	Height int    `json:"height"`
	Lines  []Line `json:"lines"`
	Timing Timing `json:"timing"`
}

// Options configures an Engine.
type Options struct {
	Det       DetOptions
	Rec       RecOptions
	DropScore float32 // discard lines whose recognition confidence is below this (default 0.5)
	// Adapters override how images are fed to each model; zero = auto.
	DetAdapter Adapter
	RecAdapter Adapter
	// Pipeline, when set to PaddlePageV1, runs that ocr-formulas pipeline
	// exactly, with PageV1's numbers, in place of the detector and
	// recogniser settings above. Its character list comes from the
	// model set's Dict (.txt) or Config (inference.yml).
	Pipeline string
	PageV1   PageV1Params
}

// Engine bundles detector and recognizer. Safe for concurrent use.
type Engine struct {
	det  *Detector
	rec  *Recognizer
	opts Options
	src  RecSource
	v1   *pageV1 // set when opts.Pipeline is PaddlePageV1
}

// ModelSet holds the raw bytes needed to build an Engine.
type ModelSet struct {
	Det, Rec []byte
	// Dict is the recognizer's character list (optional when Config or the
	// model's metadata holds one).
	Dict []byte
	// Config is a companion config file (config.json, a YAML model card)
	// with vocab, mean/std or input shape. Optional.
	Config []byte
	// RecName is the recogniser's file name, used to pick its list from a
	// config that holds one character list per model.
	RecName string
}

// New builds an engine from model bytes.
func New(ms ModelSet, opts Options) (*Engine, error) {
	dm, err := onnx.Load(ms.Det)
	if err != nil {
		return nil, fmt.Errorf("detection model: %w", err)
	}
	rm, err := onnx.Load(ms.Rec)
	if err != nil {
		return nil, fmt.Errorf("recognition model: %w", err)
	}
	var v1 *pageV1
	switch opts.Pipeline {
	case "":
		if opts.DropScore == 0 {
			opts.DropScore = 0.5
		}
	case PaddlePageV1:
		if v1, err = newPageV1(dm, rm, ms.Dict, ms.Config); err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("unknown pipeline %q", opts.Pipeline)
	}
	src := RecSource{}
	if len(ms.Dict) > 0 {
		src.Vocab = LoadDictLines(ms.Dict)
	}
	if len(ms.Config) > 0 {
		src.Config = ParseConfigFor(ms.Config, ms.RecName)
	}
	det, err := NewDetector(dm, opts.Det, opts.DetAdapter)
	if err != nil {
		return nil, err
	}
	rec, err := NewRecognizer(rm, src, opts.RecAdapter, recOpts(opts.Rec, det))
	if err != nil {
		return nil, err
	}
	return &Engine{det: det, rec: rec, opts: opts, src: src, v1: v1}, nil
}

// WithOptions returns an engine that shares e's loaded models but uses
// different detection settings, drop score and adapters. It is cheap: no
// model is reloaded, so settings can change per request.
func (e *Engine) WithOptions(o Options) (*Engine, error) {
	if o.DropScore == 0 && e.v1 == nil {
		o.DropScore = e.opts.DropScore
	}
	o.Rec = e.opts.Rec
	o.Pipeline = e.opts.Pipeline
	n := &Engine{det: e.det.withOptions(o.Det), rec: e.rec, opts: o, src: e.src, v1: e.v1}
	var err error
	if !sameAdapter(o.DetAdapter, e.opts.DetAdapter) {
		if n.det, err = NewDetector(e.det.model, o.Det, o.DetAdapter); err != nil {
			return nil, err
		}
	}
	if !sameAdapter(o.RecAdapter, e.opts.RecAdapter) {
		if n.rec, err = NewRecognizer(e.rec.model, e.src, o.RecAdapter, recOpts(o.Rec, n.det)); err != nil {
			return nil, err
		}
	}
	return n, nil
}

func sameAdapter(a, b Adapter) bool {
	return a.Norm == b.Norm && a.Color == b.Color && a.Blank == b.Blank && a.Resize == b.Resize && a.Words == b.Words &&
		fmt.Sprint(a.Mean, a.Std) == fmt.Sprint(b.Mean, b.Std)
}

// Options returns the engine's effective options.
func (e *Engine) Options() Options {
	o := e.opts
	o.Det = e.det.opts
	return o
}

// ModelInfo is what the engine detected about its models.
type ModelInfo struct {
	Det DetInfo `json:"det"`
	Rec RecInfo `json:"rec"`
}

// Info reports how each model is being fed and read.
func (e *Engine) Info() ModelInfo { return ModelInfo{Det: e.det.Info(), Rec: e.rec.Info()} }

// Pipeline names the ocr-formulas pipeline the engine runs, or "" for
// ocrkit's own.
func (e *Engine) Pipeline() string { return e.opts.Pipeline }

// Process runs detection + recognition on an image.
func (e *Engine) Process(img image.Image) (*Result, error) {
	if e.v1 != nil {
		return e.processV1(img)
	}
	return e.ProcessRGB(FromImage(img))
}

// PageLines runs the engine's ocr-formulas pipeline and returns its lines
// as the pipeline defines them, before ocrkit drops any.
func (e *Engine) PageLines(img image.Image) ([]PageLine, error) {
	if e.v1 == nil {
		return nil, errors.New("this engine runs no ocr-formulas pipeline")
	}
	return e.v1.lines(img, e.opts.PageV1)
}

func (e *Engine) processV1(img image.Image) (*Result, error) {
	t0 := time.Now()
	lines, err := e.v1.lines(img, e.opts.PageV1)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	res := &Result{Width: b.Dx(), Height: b.Dy()}
	for _, l := range lines {
		text := strings.TrimSpace(l.Text)
		if text == "" || l.Confidence < float64(e.opts.DropScore) {
			continue
		}
		q := Quad{{float64(l.X0), float64(l.Y0)}, {float64(l.X1), float64(l.Y0)}, {float64(l.X1), float64(l.Y1)}, {float64(l.X0), float64(l.Y1)}}
		ln := Line{Text: l.Text, Confidence: float32(l.Confidence), Box: q, BBox: q.Bounds()}
		ln.Words = splitWords(RecResult{Text: l.Text, CharPos: l.charPos}, q)
		ln.Text = text
		res.Lines = append(res.Lines, ln)
	}
	d := time.Since(t0)
	res.Timing = Timing{Total: d, Detect: d}
	return res, nil
}

// ProcessRGB is Process on an already-converted raster.
func (e *Engine) ProcessRGB(rgb *RGB) (*Result, error) {
	if e.v1 != nil {
		return e.processV1(rgb.Image())
	}
	t0 := time.Now()
	quads, scores, err := e.det.Detect(rgb)
	if err != nil {
		return nil, err
	}
	t1 := time.Now()
	crops := make([]*RGB, len(quads))
	for i, q := range quads {
		crops[i] = rgb.CropQuad(q)
	}
	recs, err := e.rec.Recognize(crops)
	if err != nil {
		return nil, err
	}
	t2 := time.Now()
	res := &Result{Width: rgb.W, Height: rgb.H}
	for i, r := range recs {
		text := strings.TrimSpace(r.Text)
		if text == "" || r.Confidence < e.opts.DropScore {
			continue
		}
		ln := Line{
			Text:       r.Text,
			Confidence: r.Confidence,
			Box:        quads[i],
			BBox:       quads[i].Bounds(),
			DetScore:   scores[i],
		}
		ln.Words = splitWords(r, quads[i])
		ln.Text = text
		res.Lines = append(res.Lines, ln)
	}
	res.Timing = Timing{Detect: t1.Sub(t0), Recognize: t2.Sub(t1), Total: time.Since(t0)}
	return res, nil
}

// splitWords estimates word boxes from CTC character positions.
func splitWords(r RecResult, q Quad) []Word {
	runes := []rune(r.Text)
	if len(runes) != len(r.CharPos) || len(runes) == 0 {
		return nil
	}
	lerp := func(a, b Point, t float64) Point { return Point{a.X + (b.X-a.X)*t, a.Y + (b.Y-a.Y)*t} }
	// approximate character half-width as half the mean spacing
	span := r.CharPos[len(runes)-1] - r.CharPos[0]
	half := 0.5 / float64(max(1, len(runes)))
	if len(runes) > 1 {
		half = span / float64(len(runes)-1) / 2
	}
	var words []Word
	start := -1
	flush := func(end int) {
		if start < 0 {
			return
		}
		t0 := clamp01(r.CharPos[start] - half)
		t1 := clamp01(r.CharPos[end] + half)
		poly := Quad{lerp(q[0], q[1], t0), lerp(q[0], q[1], t1), lerp(q[3], q[2], t1), lerp(q[3], q[2], t0)}
		words = append(words, Word{Text: string(runes[start : end+1]), BBox: poly.Bounds()})
		start = -1
	}
	for i, c := range runes {
		if unicode.IsSpace(c) {
			flush(i - 1)
			continue
		}
		if start < 0 {
			start = i
		}
	}
	flush(len(runes) - 1)
	return words
}

func clamp01(v float64) float64 { return min(1, max(0, v)) }

// recOpts passes the detector's calibrated normalisation to the
// recogniser as a tie-breaker.
func recOpts(o RecOptions, det *Detector) RecOptions {
	if o.PreferNorm == "" && det != nil && det.info.Calibrated != "" {
		o.PreferNorm = det.info.Norm
	}
	return o
}
