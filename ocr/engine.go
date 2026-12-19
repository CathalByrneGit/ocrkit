// Package ocr implements a PaddleOCR-compatible text detection and
// recognition pipeline on top of the pure-Go ONNX runtime.
package ocr

import (
	"fmt"
	"image"
	"strings"
	"time"
	"unicode"

	onnx "github.com/ocrkit/goonnx"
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
}

// Engine bundles detector and recognizer. Safe for concurrent use.
type Engine struct {
	det  *Detector
	rec  *Recognizer
	opts Options
}

// ModelSet holds the raw bytes needed to build an Engine.
type ModelSet struct {
	Det, Rec, Dict []byte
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
	if opts.DropScore == 0 {
		opts.DropScore = 0.5
	}
	return &Engine{
		det:  NewDetector(dm, opts.Det),
		rec:  NewRecognizer(rm, LoadDict(ms.Dict), opts.Rec),
		opts: opts,
	}, nil
}

// WithOptions returns an engine that shares e's loaded models but uses
// different detection settings and drop score. It is cheap: no model is
// reloaded, so settings can change per request.
func (e *Engine) WithOptions(o Options) *Engine {
	if o.DropScore == 0 {
		o.DropScore = e.opts.DropScore
	}
	o.Rec = e.opts.Rec
	return &Engine{det: NewDetector(e.det.model, o.Det), rec: e.rec, opts: o}
}

// Options returns the engine's effective options.
func (e *Engine) Options() Options {
	o := e.opts
	o.Det = e.det.opts
	return o
}

// Process runs detection + recognition on an image.
func (e *Engine) Process(img image.Image) (*Result, error) {
	return e.ProcessRGB(FromImage(img))
}

// ProcessRGB is Process on an already-converted raster.
func (e *Engine) ProcessRGB(rgb *RGB) (*Result, error) {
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
