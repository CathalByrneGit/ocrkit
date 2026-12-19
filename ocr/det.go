package ocr

import (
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

// Detector finds text regions with a DBNet ONNX model.
type Detector struct {
	model *onnx.Model
	opts  DetOptions
}

func NewDetector(m *onnx.Model, opts DetOptions) *Detector {
	opts.defaults()
	return &Detector{model: m, opts: opts}
}

var detMean = [3]float32{0.485, 0.456, 0.406}
var detStd = [3]float32{0.229, 0.224, 0.225}

// Detect returns text quads in source image coordinates, in reading order.
func (d *Detector) Detect(img *RGB) ([]Quad, []float32, error) {
	// resize: limit longest side, round to multiples of 32
	ratio := 1.0
	if mx := max(img.W, img.H); mx > d.opts.MaxSide {
		ratio = float64(d.opts.MaxSide) / float64(mx)
	}
	rh := max(int(math.Round(float64(img.H)*ratio/32))*32, 32)
	rw := max(int(math.Round(float64(img.W)*ratio/32))*32, 32)
	small := img.Resize(rw, rh)
	x := onnx.NewFloat(1, 3, rh, rw)
	plane := rh * rw
	for i := 0; i < plane; i++ {
		// BGR order, as PaddleOCR reads with OpenCV
		for c := 0; c < 3; c++ {
			v := float32(small.Pix[i*3+(2-c)]) / 255
			x.F[c*plane+i] = (v - detMean[c]) / detStd[c]
		}
	}
	out, err := d.model.Run(map[string]*onnx.Tensor{d.model.Inputs[0].Name: x})
	if err != nil {
		return nil, nil, err
	}
	pred := out[d.model.Outputs[0].Name]
	ph, pw := pred.Shape[2], pred.Shape[3]
	quads, scores := d.boxesFromBitmap(pred.F[:ph*pw], pw, ph, img.W, img.H)
	return sortQuads(quads, scores)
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
