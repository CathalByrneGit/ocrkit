package ocr

import (
	"fmt"
	"math"
	"sort"

	onnx "github.com/ocrkit/goonnx"
)

// DetOptions configures the DB text detector post-processing.
type DetOptions struct {
	MaxSide     int     // longest side fed to the detector (default 960)
	Thresh      float32 // binarisation threshold (default 0.3)
	BoxThresh   float32 // minimum mean probability inside a box (default 0.6)
	UnclipRatio float64 // box expansion ratio (default 1.8)
	MinSize     float64 // minimum box short side in pixels (default 3)
}

func (o *DetOptions) defaults() {
	if o.MaxSide == 0 {
		o.MaxSide = 960
	}
	if o.Thresh == 0 {
		o.Thresh = 0.3
	}
	if o.BoxThresh == 0 {
		o.BoxThresh = 0.6
	}
	if o.UnclipRatio == 0 {
		o.UnclipRatio = 1.8
	}
	if o.MinSize == 0 {
		o.MinSize = 3
	}
}

// Detector finds text regions with a segmentation-style ONNX model that
// outputs a text probability map: DBNet (PaddleOCR, docTR) and CRAFT-like
// models. Input layout and fixed sizes come from the model; the output map
// is the first channel, passed through a sigmoid when it holds logits.
type Detector struct {
	model *onnx.Model
	opts  DetOptions
	feed  *feeder
	fixH  int // fixed input size, 0 when dynamic
	fixW  int
	info  DetInfo
}

// DetInfo describes what auto-detection decided, for display.
type DetInfo struct {
	Input string `json:"input"`
	Norm  string `json:"norm"`
	Color string `json:"color"`
}

// NewDetector prepares a detector. a overrides colour and normalisation
// (default: ImageNet statistics on BGR, as PaddleOCR).
func NewDetector(m *onnx.Model, opts DetOptions, a Adapter) (*Detector, error) {
	opts.defaults()
	f, err := newFeeder(m, a, ModelConfig{}, "imagenet", true)
	if err != nil {
		return nil, fmt.Errorf("detection model: %w", err)
	}
	nhwc, _, h, w, _ := inputLayout(m)
	d := &Detector{model: m, opts: opts, feed: f, fixH: h, fixW: w}
	lay := "NCHW"
	if nhwc {
		lay = "NHWC"
	}
	dim := func(v int) string {
		if v <= 0 {
			return "?"
		}
		return fmt.Sprint(v)
	}
	d.info = DetInfo{Input: fmt.Sprintf("%s %d×%s×%s", lay, f.ch, dim(h), dim(w)), Norm: a.Norm, Color: a.Color}
	if auto(a.Norm) {
		d.info.Norm = "imagenet"
	}
	if auto(a.Color) {
		d.info.Color = map[bool]string{true: "bgr", false: "rgb"}[f.bgr]
	}
	return d, nil
}

// Info reports what the detector detected about its model.
func (d *Detector) Info() DetInfo { return d.info }

// withOptions shares the model and input handling with new thresholds.
func (d *Detector) withOptions(o DetOptions) *Detector {
	o.defaults()
	c := *d
	c.opts = o
	return &c
}

// Detect returns text quads in source image coordinates, in reading order.
func (d *Detector) Detect(img *RGB) ([]Quad, []float32, error) {
	var rh, rw int
	if d.fixH > 0 && d.fixW > 0 {
		rh, rw = d.fixH, d.fixW
	} else {
		// limit the longest side, round to multiples of 32
		ratio := 1.0
		if mx := max(img.W, img.H); mx > d.opts.MaxSide {
			ratio = float64(d.opts.MaxSide) / float64(mx)
		}
		rh = max(int(math.Round(float64(img.H)*ratio/32))*32, 32)
		rw = max(int(math.Round(float64(img.W)*ratio/32))*32, 32)
	}
	small := img.Resize(rw, rh)
	x := d.feed.tensor(1, rh, rw)
	d.feed.put(x, 0, small, rh, rw)
	out, err := d.model.Run(map[string]*onnx.Tensor{d.model.Inputs[0].Name: x})
	if err != nil {
		return nil, nil, err
	}
	prob, pw, ph, err := probMap(out[d.model.Outputs[0].Name])
	if err != nil {
		return nil, nil, err
	}
	quads, scores := d.boxesFromBitmap(prob, pw, ph, img.W, img.H)
	return sortQuads(quads, scores)
}

// probMap takes the text probability map out of a detector's output:
// [1,C,H,W] or [1,H,W,C] (first channel) or [1,H,W], applying a sigmoid
// when the values are logits.
func probMap(t *onnx.Tensor) ([]float32, int, int, error) {
	if t == nil {
		return nil, 0, 0, fmt.Errorf("detection model: no output")
	}
	var h, w int
	var at func(y, x int) float32
	s := t.Shape
	switch {
	case len(s) == 4 && s[1] <= 4 && s[1] < s[2]: // NCHW
		h, w = s[2], s[3]
		at = func(y, x int) float32 { return t.F[y*w+x] }
	case len(s) == 4 && s[3] <= 4: // NHWC (CRAFT: region, affinity)
		h, w = s[1], s[2]
		c := s[3]
		at = func(y, x int) float32 { return t.F[(y*w+x)*c] }
	case len(s) == 3:
		h, w = s[1], s[2]
		at = func(y, x int) float32 { return t.F[y*w+x] }
	default:
		return nil, 0, 0, fmt.Errorf("detection model: expected a probability map output like [1,1,H,W], got %v: not a text detector", s)
	}
	out := make([]float32, h*w)
	logits := false
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			v := at(y, x)
			out[y*w+x] = v
			if v < 0 || v > 1 {
				logits = true
			}
		}
	}
	if logits {
		for i, v := range out {
			out[i] = float32(1 / (1 + math.Exp(-float64(v))))
		}
	}
	return out, w, h, nil
}

func (d *Detector) boxesFromBitmap(pred []float32, w, h, destW, destH int) ([]Quad, []float32) {
	thr := d.opts.Thresh
	labels := make([]int32, w*h)
	var quads []Quad
	var scores []float32
	stack := make([]int, 0, 1024)
	var label int32
	for start := range pred {
		if pred[start] <= thr || labels[start] != 0 {
			continue
		}
		label++
		// flood fill (8-connectivity), collecting the row extents of the component
		rowMin := map[int]int{}
		rowMax := map[int]int{}
		count := 0
		stack = append(stack[:0], start)
		labels[start] = label
		for len(stack) > 0 {
			p := stack[len(stack)-1]
			stack = stack[:len(stack)-1]
			px, py := p%w, p/w
			count++
			if v, ok := rowMin[py]; !ok || px < v {
				rowMin[py] = px
			}
			if v, ok := rowMax[py]; !ok || px > v {
				rowMax[py] = px
			}
			for dy := -1; dy <= 1; dy++ {
				ny := py + dy
				if ny < 0 || ny >= h {
					continue
				}
				for dx := -1; dx <= 1; dx++ {
					nx := px + dx
					if nx < 0 || nx >= w || (dx == 0 && dy == 0) {
						continue
					}
					q := ny*w + nx
					if labels[q] == 0 && pred[q] > thr {
						labels[q] = label
						stack = append(stack, q)
					}
				}
			}
		}
		if count < 4 || len(quads) >= 1000 {
			continue
		}
		pts := make([]Point, 0, 2*len(rowMin))
		for y, x0 := range rowMin {
			pts = append(pts, Point{float64(x0), float64(y)}, Point{float64(rowMax[y]), float64(y)})
		}
		rr := minAreaRect(pts)
		if math.Min(rr.w, rr.h) < d.opts.MinSize {
			continue
		}
		box := orderQuad(rr.corners())
		score := boxScore(pred, w, h, box)
		if score < d.opts.BoxThresh {
			continue
		}
		// unclip: offset the rectangle outwards by area*ratio/perimeter
		area := rr.w * rr.h
		perim := 2 * (rr.w + rr.h)
		dd := area * d.opts.UnclipRatio / perim
		rr.w += 2 * dd
		rr.h += 2 * dd
		if math.Min(rr.w, rr.h) < d.opts.MinSize+2 {
			continue
		}
		box = orderQuad(rr.corners())
		sx, sy := float64(destW)/float64(w), float64(destH)/float64(h)
		for i := range box {
			box[i].X = math.Max(0, math.Min(float64(destW), math.Round(box[i].X*sx)))
			box[i].Y = math.Max(0, math.Min(float64(destH), math.Round(box[i].Y*sy)))
		}
		if dist(box[0], box[1]) <= 3 || dist(box[0], box[3]) <= 3 {
			continue
		}
		quads = append(quads, box)
		scores = append(scores, score)
	}
	return quads, scores
}

func boxScore(pred []float32, w, h int, q Quad) float32 {
	r := q.Bounds()
	x0, x1 := max(0, int(math.Floor(r.X0))), min(w-1, int(math.Ceil(r.X1)))
	y0, y1 := max(0, int(math.Floor(r.Y0))), min(h-1, int(math.Ceil(r.Y1)))
	var sum float64
	n := 0
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			if pointInConvexQuad(q, float64(x), float64(y)) {
				sum += float64(pred[y*w+x])
				n++
			}
		}
	}
	if n == 0 {
		return 0
	}
	return float32(sum / float64(n))
}

// sortQuads orders boxes top-to-bottom, left-to-right (PaddleOCR sorted_boxes).
func sortQuads(q []Quad, s []float32) ([]Quad, []float32, error) {
	idx := make([]int, len(q))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool {
		pa, pb := q[idx[a]][0], q[idx[b]][0]
		if pa.Y != pb.Y {
			return pa.Y < pb.Y
		}
		return pa.X < pb.X
	})
	for i := 0; i < len(idx)-1; i++ {
		for j := i; j >= 0; j-- {
			a, b := q[idx[j]][0], q[idx[j+1]][0]
			if math.Abs(b.Y-a.Y) < 10 && b.X < a.X {
				idx[j], idx[j+1] = idx[j+1], idx[j]
			} else {
				break
			}
		}
	}
	oq := make([]Quad, len(q))
	os := make([]float32, len(q))
	for i, k := range idx {
		oq[i], os[i] = q[k], s[k]
	}
	return oq, os, nil
}
