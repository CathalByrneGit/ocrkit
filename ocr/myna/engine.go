// Package myna reads whole pages with the models of myna-ocr (Apache-2.0): a
// pure-Go port of its line reading, layout, tables and reading order.
package myna

import (
	"encoding/json"
	"image"
	"os"
	"path/filepath"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Engine holds the loaded models.
type Engine struct {
	lines  *lineReader
	layout *layoutModel
	onet   *onnx.Model
	math   *mathReader
	gate   *inlineGate
	// the Latin recogniser's line frame
	scale, shift float64
}

// Open loads the models in dir.
func Open(dir string) (*Engine, error) {
	e := &Engine{}
	var err error
	if e.lines, err = openLines(dir); err != nil {
		return nil, err
	}
	if e.layout, err = openLayout(dir); err != nil {
		return nil, err
	}
	if e.onet, err = onnx.LoadFile(filepath.Join(dir, "orient.onnx")); err != nil {
		return nil, err
	}
	if e.math, err = openMath(dir); err != nil {
		return nil, err
	}
	if e.gate, err = openGate(dir); err != nil {
		return nil, err
	}
	b, err := os.ReadFile(filepath.Join(dir, "meta.json"))
	if err != nil {
		return nil, err
	}
	meta := struct {
		Scale float64 `json:"h_scale"`
		Shift float64 `json:"dy"`
	}{Scale: 1}
	if err := json.Unmarshal(b, &meta); err != nil {
		return nil, err
	}
	e.scale, e.shift = meta.Scale, meta.Shift
	return e, nil
}

// unturn maps a box of a w x h page turned k quarters counter-clockwise back.
func unturn(b [4]float32, k int, w, h float32) [4]float32 {
	var x0, y0, x1, y1 float32
	switch (4 - k) % 4 {
	case 1:
		x0, y0, x1, y1 = b[1], w-b[0], b[3], w-b[2]
	case 2:
		x0, y0, x1, y1 = w-b[0], h-b[1], w-b[2], h-b[3]
	case 3:
		x0, y0, x1, y1 = h-b[1], b[0], h-b[3], b[2]
	default:
		return b
	}
	return [4]float32{min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)}
}

// words is the Latin recogniser's word list.
func (e *Engine) words() *wordList { return e.lines.rec.latin.lex.words }

// mapBoxes moves every box of the page.
func (p *page) mapBoxes(f func([4]float32) [4]float32) {
	for i := range p.segs {
		s := &p.segs[i]
		s.box = f(s.box)
		for k := range s.words {
			s.words[k].box = f(s.words[k].box)
		}
	}
	for i := range p.blocks {
		p.blocks[i].box = f(p.blocks[i].box)
	}
}

// read reads one page image: straightened, turned upright, read and laid out,
// with its boxes back on the image as given.
func (e *Engine) read(given *image.Gray) (*page, error) {
	w0, h0 := given.Rect.Dx(), given.Rect.Dy()
	g, angle := deskew(given)
	k, err := e.orient(g)
	if err != nil {
		return nil, err
	}
	g = quarter(g, k)
	segs, err := e.lines.lines(g)
	if err != nil {
		return nil, err
	}
	var pm *pageMath
	if len(segs) > 0 {
		if segs, pm, err = e.displayMath(g, segs); err != nil {
			return nil, err
		}
		if segs, err = e.proposeMath(g, segs); err != nil {
			return nil, err
		}
	}
	p, err := e.layout.page(g, segs, func(segs []segment, blocks []block) error { return e.inlineMath(g, segs, blocks, pm) })
	if err != nil {
		return nil, err
	}
	if k != 0 {
		w, h := float32(p.width), float32(p.height)
		p.mapBoxes(func(b [4]float32) [4]float32 { return unturn(b, k, w, h) })
		p.width, p.height = w0, h0
	}
	if angle != 0 {
		m := rotation(float64(w0)/2, float64(h0)/2, -angle)
		var f [6]float32
		for i, v := range m {
			f[i] = float32(v)
		}
		p.mapBoxes(func(b [4]float32) [4]float32 {
			var out [4]float32
			for i, c := range [4][2]float32{{b[0], b[1]}, {b[2], b[1]}, {b[0], b[3]}, {b[2], b[3]}} {
				x := float32(float32(c[0]*f[0])+float32(c[1]*f[1])) + f[2]
				y := float32(float32(c[0]*f[3])+float32(c[1]*f[4])) + f[5]
				if i == 0 {
					out = [4]float32{x, y, x, y}
				}
				out = [4]float32{min(out[0], x), min(out[1], y), max(out[2], x), max(out[3], y)}
			}
			return [4]float32{max(0, out[0]), max(0, out[1]), min(float32(w0), out[2]), min(float32(h0), out[3])}
		})
	}
	return p, nil
}
