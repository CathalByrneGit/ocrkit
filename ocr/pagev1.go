package ocr

import (
	"errors"
	"fmt"
	"image"
	"image/color"
	"math"
	"sort"
	"strings"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
)

// PaddlePageV1 is ocr-formulas' paddle-page-v1 pipeline, implemented as
// the catalogue's README specifies it (and as the R runtime, ocrformulas,
// does), so that a formula reads the same lines in either runtime.
const PaddlePageV1 = "paddle-page-v1"

// PageV1Params are the numbers of paddle-page-v1 that runtimes may expose
// as settings. Zero fields take the pipeline's values.
type PageV1Params struct {
	MaxSide   int     // longest detector side (1280)
	Thresh    float64 // binarisation threshold (0.3)
	BoxThresh float64 // minimum mean probability over a box (0.5)
	Pad       float64 // box expansion: pad = Pad * area / perimeter (1.5)
}

// PageV1Defaults are paddle-page-v1's own values.
var PageV1Defaults = PageV1Params{MaxSide: 1280, Thresh: 0.3, BoxThresh: 0.5, Pad: 1.5}

func (p PageV1Params) filled() PageV1Params {
	d := PageV1Defaults
	if p.MaxSide > 0 {
		d.MaxSide = p.MaxSide
	}
	if p.Thresh > 0 {
		d.Thresh = p.Thresh
	}
	if p.BoxThresh > 0 {
		d.BoxThresh = p.BoxThresh
	}
	if p.Pad > 0 {
		d.Pad = p.Pad
	}
	return d
}

// PageLine is one line as paddle-page-v1 returns it: the crop's box in
// page pixels ([X0,X1) by [Y0,Y1)), the text and its confidence.
type PageLine struct {
	Text       string
	X0, Y0     int
	X1, Y1     int
	Confidence float64
	// charPos: per rune of Text, its centre as a fraction of the crop width.
	charPos []float64
}

type pageV1 struct {
	det, rec *onnx.Model
	classes  []string // blank, the config's classes, space
}

// newPageV1 prepares the pipeline. The character list is a PaddleOCR
// dictionary .txt (dict) or inference.yml (config).
func newPageV1(det, rec *onnx.Model, dict, config []byte) (*pageV1, error) {
	var chars []string
	var err error
	switch {
	case len(dict) > 0:
		chars, err = PaddleTxtClasses(dict)
	case len(config) > 0:
		chars, err = PaddleYmlClasses(config)
	default:
		err = errors.New("no character list")
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", PaddlePageV1, err)
	}
	return &pageV1{det: det, rec: rec, classes: append(append([]string{""}, chars...), " ")}, nil
}

// PaddleTxtClasses reads a PaddleOCR dictionary: each line is one class,
// kept as written, ignoring one trailing newline and carriage returns.
func PaddleTxtClasses(b []byte) ([]string, error) {
	s := strings.ReplaceAll(string(b), "\r", "")
	s = strings.TrimSuffix(s, "\n")
	if s == "" {
		return nil, errors.New("empty character list")
	}
	out := strings.Split(s, "\n")
	for i, c := range out {
		if c == "" {
			return nil, fmt.Errorf("character list line %d is empty", i+1)
		}
	}
	return out, nil
}

// PaddleYmlClasses reads the classes of an inference.yml: the "  - "
// entries after its single character_dict: line, with one layer of single
// quotes removed and ” read as '.
func PaddleYmlClasses(b []byte) ([]string, error) {
	lines := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	start := -1
	for i, l := range lines {
		if strings.TrimSpace(l) == "character_dict:" {
			if start >= 0 {
				return nil, errors.New("inference.yml has two character_dict lines")
			}
			start = i
		}
	}
	if start < 0 || start == len(lines)-1 {
		return nil, errors.New("inference.yml has no character_dict")
	}
	var out []string
	for _, l := range lines[start+1:] {
		c, ok := strings.CutPrefix(l, "  - ")
		if !ok {
			return nil, fmt.Errorf("inference.yml: unexpected line %q after character_dict", l)
		}
		if len(c) >= 2 && c[0] == '\'' && c[len(c)-1] == '\'' {
			c = c[1 : len(c)-1]
		}
		if c == "''" {
			c = "'"
		}
		if c == "" {
			return nil, errors.New("inference.yml: empty class")
		}
		out = append(out, c)
	}
	return out, nil
}

// page holds an image as straight (non-premultiplied) 16-bit RGBA.
type page struct {
	w, h int
	px   []uint16
}

func pageOf(img image.Image) *page {
	b := img.Bounds()
	p := &page{w: b.Dx(), h: b.Dy(), px: make([]uint16, b.Dx()*b.Dy()*4)}
	i := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		for x := b.Min.X; x < b.Max.X; x++ {
			c := color.NRGBA64Model.Convert(img.At(x, y)).(color.NRGBA64)
			p.px[i], p.px[i+1], p.px[i+2], p.px[i+3] = c.R, c.G, c.B, c.A
			i += 4
		}
	}
	return p
}

// value is channel c (0 R, 1 G, 2 B) of pixel (x, y) in [0,1], composited
// on white where the pixel is not opaque.
func (p *page) value(x, y, c int) float64 {
	i := (y*p.w + x) * 4
	v := float64(p.px[i+c]) / 65535
	if a := p.px[i+3]; a != 65535 {
		v = 1 - (1-v)*(float64(a)/65535)
	}
	return v
}

// nearest is the sampled source index for output index i of k: floor((i +
// 0.5) * n / k).
func nearest(i, n, k int) int { return int(math.Floor((float64(i) + 0.5) * float64(n) / float64(k))) }

var (
	v1Mean = [3]float64{0.485, 0.456, 0.406} // applied to B, G, R
	v1SD   = [3]float64{0.229, 0.224, 0.225}
)

// lines runs paddle-page-v1 on one page.
func (v *pageV1) lines(img image.Image, prm PageV1Params) ([]PageLine, error) {
	prm = prm.filled()
	pg := pageOf(img)
	if pg.w == 0 || pg.h == 0 {
		return nil, nil
	}
	// 1. detector size and nearest sampling
	scale := math.Min(1, float64(prm.MaxSide)/float64(max(pg.w, pg.h)))
	dim := func(side int) int {
		return max(32, 32*int(math.RoundToEven(float64(side)*scale/32)))
	}
	dh, dw := dim(pg.h), dim(pg.w)
	// 2. BGR, ImageNet mean and SD, NCHW
	x := onnx.NewFloat(1, 3, dh, dw)
	for yy := 0; yy < dh; yy++ {
		sy := nearest(yy, pg.h, dh)
		for xx := 0; xx < dw; xx++ {
			sx := nearest(xx, pg.w, dw)
			for c := 0; c < 3; c++ { // c: B, G, R
				val := pg.value(sx, sy, 2-c)
				x.F[(c*dh+yy)*dw+xx] = float32((val - v1Mean[c]) / v1SD[c])
			}
		}
	}
	out, err := v.det.Run(map[string]*onnx.Tensor{v.det.Inputs[0].Name: x})
	if err != nil {
		return nil, err
	}
	pt := out[v.det.Outputs[0].Name]
	if pt == nil || pt.DType != onnx.Float32 || len(pt.Shape) != 4 || pt.Shape[0] != 1 {
		return nil, fmt.Errorf("%s: detector output is not [1,C,H,W]", PaddlePageV1)
	}
	mh, mw := pt.Shape[2], pt.Shape[3]
	prob := pt.F[:mh*mw] // channel 0
	// 3.-4. components, filters, padded boxes in page pixels
	boxes := v1Boxes(prob, mw, mh, prm)
	sx, sy := float64(pg.w)/float64(mw), float64(pg.h)/float64(mh)
	var crops []PageLine
	for _, b := range boxes {
		x0 := max(0, int(math.RoundToEven(b[0]*sx)))
		y0 := max(0, int(math.RoundToEven(b[1]*sy)))
		x1 := min(pg.w, int(math.RoundToEven(b[2]*sx)))
		y1 := min(pg.h, int(math.RoundToEven(b[3]*sy)))
		if x1 > x0 && y1 > y0 {
			crops = append(crops, PageLine{X0: x0, Y0: y0, X1: x1, Y1: y1})
		}
	}
	// 5. read each crop
	errs := make([]error, len(crops))
	var wg sync.WaitGroup
	sem := make(chan struct{}, 4)
	for i := range crops {
		wg.Add(1)
		sem <- struct{}{}
		go func(l *PageLine) {
			defer func() { <-sem; wg.Done() }()
			errs[i] = v.readLine(pg, l)
		}(&crops[i])
	}
	wg.Wait()
	for _, err := range errs {
		if err != nil {
			return nil, err
		}
	}
	return orderV1(crops), nil
}

// v1Boxes finds 8-connected components above Thresh and returns their
// padded boxes (x0, y0, x1, y1) on the map, exclusive ends.
func v1Boxes(prob []float32, w, h int, prm PageV1Params) [][4]float64 {
	parent := make([]int32, w*h)
	for i := range parent {
		parent[i] = -1
	}
	var find func(i int32) int32
	find = func(i int32) int32 {
		for parent[i] != i {
			parent[i] = parent[parent[i]]
			i = parent[i]
		}
		return i
	}
	union := func(a, b int32) {
		ra, rb := find(a), find(b)
		if ra != rb {
			if ra < rb {
				parent[rb] = ra
			} else {
				parent[ra] = rb
			}
		}
	}
	on := func(i int) bool { return float64(prob[i]) > prm.Thresh }
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			i := y*w + x
			if !on(i) {
				continue
			}
			parent[i] = int32(i)
			for _, d := range [][2]int{{-1, 0}, {-1, -1}, {0, -1}, {1, -1}} {
				nx, ny := x+d[0], y+d[1]
				if nx >= 0 && nx < w && ny >= 0 && parent[ny*w+nx] >= 0 {
					union(int32(i), int32(ny*w+nx))
				}
			}
		}
	}
	type bb struct{ x0, y0, x1, y1 int }
	comp := map[int32]*bb{}
	var order []int32
	for i := range parent {
		if parent[i] < 0 {
			continue
		}
		r := find(int32(i))
		x, y := i%w, i/w
		b, ok := comp[r]
		if !ok {
			b = &bb{x, y, x + 1, y + 1}
			comp[r] = b
			order = append(order, r)
			continue
		}
		b.x0, b.x1 = min(b.x0, x), max(b.x1, x+1)
		b.y0, b.y1 = min(b.y0, y), max(b.y1, y+1)
	}
	var out [][4]float64
	for _, r := range order {
		b := comp[r]
		bw, bh := b.x1-b.x0, b.y1-b.y0
		if min(bw, bh) < 3 {
			continue
		}
		var s float64
		for y := b.y0; y < b.y1; y++ {
			for _, p := range prob[y*w+b.x0 : y*w+b.x1] {
				s += float64(p)
			}
		}
		if s/float64(bw*bh) < prm.BoxThresh {
			continue
		}
		pad := prm.Pad * float64(bw) * float64(bh) / (2 * float64(bw+bh))
		out = append(out, [4]float64{float64(b.x0) - pad, float64(b.y0) - pad, float64(b.x1) + pad, float64(b.y1) + pad})
	}
	return out
}

// readLine runs paddle-ctc-v1 on the crop of l.
func (v *pageV1) readLine(pg *page, l *PageLine) error {
	cw, ch := l.X1-l.X0, l.Y1-l.Y0
	w := int(math.Ceil(float64(cw) * 48 / float64(ch)))
	if w > 3200 {
		return fmt.Errorf("%s: a line %d pixels wide at height 48 is over the 3200 limit", PaddlePageV1, w)
	}
	pw := max(320, w)
	x := onnx.NewFloat(1, 3, 48, pw) // zeros: the right padding
	for yy := 0; yy < 48; yy++ {
		sy := l.Y0 + nearest(yy, ch, 48)
		for xx := 0; xx < w; xx++ {
			sx := l.X0 + nearest(xx, cw, w)
			for c := 0; c < 3; c++ { // B, G, R
				x.F[(c*48+yy)*pw+xx] = float32(pg.value(sx, sy, 2-c)*2 - 1)
			}
		}
	}
	out, err := v.rec.Run(map[string]*onnx.Tensor{v.rec.Inputs[0].Name: x})
	if err != nil {
		return err
	}
	pt := out[v.rec.Outputs[0].Name]
	if pt == nil || pt.DType != onnx.Float32 || len(pt.Shape) != 3 || pt.Shape[0] != 1 {
		return fmt.Errorf("%s: reader output is not [1,T,C]", PaddlePageV1)
	}
	T, C := pt.Shape[1], pt.Shape[2]
	if C != len(v.classes) {
		return fmt.Errorf("%s: reader has %d classes, the character list %d", PaddlePageV1, C, len(v.classes))
	}
	var sb strings.Builder
	var sum float64
	n, prev := 0, -1
	for t := 0; t < T; t++ {
		row := pt.F[t*C : (t+1)*C]
		best := 0
		for k := 1; k < C; k++ {
			if row[k] > row[best] {
				best = k
			}
		}
		if best != 0 && best != prev {
			sb.WriteString(v.classes[best])
			sum += float64(row[best])
			n++
			centre := (float64(t) + 0.5) * float64(pw) / float64(T) / float64(w)
			for range v.classes[best] {
				l.charPos = append(l.charPos, math.Min(1, centre))
			}
		}
		prev = best
	}
	l.Text = sb.String()
	if n > 0 {
		l.Confidence = sum / float64(n)
	}
	return nil
}

// orderV1 puts lines in reading order: rows by vertical centre (a new row
// when a centre is more than 0.45 times its line's height below the
// current row's first centre), then left, top, right and bottom edges.
func orderV1(ls []PageLine) []PageLine {
	mid := func(l PageLine) float64 { return float64(l.Y0+l.Y1) / 2 }
	idx := make([]int, len(ls))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return mid(ls[idx[a]]) < mid(ls[idx[b]]) })
	rows := make([]int, len(ls))
	baseline, row := math.Inf(-1), 0
	for _, i := range idx {
		if mid(ls[i])-baseline > float64(ls[i].Y1-ls[i].Y0)*0.45 {
			baseline = mid(ls[i])
			row++
		}
		rows[i] = row
	}
	out := make([]int, len(ls))
	copy(out, idx)
	sort.SliceStable(out, func(a, b int) bool {
		p, q := ls[out[a]], ls[out[b]]
		if rows[out[a]] != rows[out[b]] {
			return rows[out[a]] < rows[out[b]]
		}
		for _, d := range [][2]int{{p.X0, q.X0}, {p.Y0, q.Y0}, {p.X1, q.X1}, {p.Y1, q.Y1}} {
			if d[0] != d[1] {
				return d[0] < d[1]
			}
		}
		return false
	})
	res := make([]PageLine, len(ls))
	for i, j := range out {
		res[i] = ls[j]
	}
	return res
}
