package myna

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"

	onnx "github.com/CathalByrneGit/goonnx"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

const (
	readBatch     = 8
	batchPixels   = 32 * 1200
	widthMultiple = 8

	refineRows  = 48
	refineWidth = 320
	refineCut   = 1.6
	refineBatch = 64
)

// seen is a line as the detector found it, or as the refiner fitted it.
type seen struct {
	centre [][2]float32
	h      float64
}

// refiner fits a detected line to the font box the recogniser was trained on.
type refiner struct{ m *onnx.Model }

func openRefiner(dir string) (*refiner, error) {
	m, err := onnx.LoadFile(filepath.Join(dir, "refine.onnx"))
	if err != nil {
		return nil, err
	}
	return &refiner{m}, nil
}

// refineInput is the wider strip around a line, as bytes of ink.
func refineInput(g *image.Gray, l seen) ([]float32, int) {
	p := inkPlane(straighten(g, l.centre, l.h*refineCut), false)
	w := max(8, cv.Round(float64(p.W*refineRows)/float64(max(p.H, 1))))
	if p.H > refineRows {
		p = cv.ResizeAreaPlane(p, w, refineRows)
	} else {
		p = cv.ResizeLinearPlane(p, w, refineRows)
	}
	skip, width := 0, w
	if w > refineWidth {
		skip, width = (w-refineWidth)/2, refineWidth
	}
	out := make([]float32, refineRows*width)
	for y := range refineRows {
		for x := range width {
			v := min(max(p.Pix[y*w+skip+x], 0), 1)
			out[y*width+x] = float32(float64(cv.Round(float64(v*255))) / 255)
		}
	}
	return out, width
}

func (r *refiner) refine(g *image.Gray, lines []seen) ([]seen, error) {
	var out []seen
	for part := range slices.Chunk(lines, refineBatch) {
		inputs := make([][]float32, len(part))
		widths := make([]int64, len(part))
		wide := 0
		for i, l := range part {
			x, w := refineInput(g, l)
			inputs[i], widths[i], wide = x, int64(w), max(wide, w)
		}
		x := make([]float32, len(part)*refineRows*wide)
		for i, in := range inputs {
			w := int(widths[i])
			for y := range refineRows {
				copy(x[(i*refineRows+y)*wide:], in[y*w:(y+1)*w])
			}
		}
		res, err := r.m.Run(map[string]*onnx.Tensor{
			"x": onnx.FromFloats(x, len(part), 1, refineRows, wide),
			"w": onnx.FromInts(widths, len(part)),
		})
		if err != nil {
			return nil, err
		}
		v := res[r.m.Outputs[0].Name].AsFloat()
		for i, l := range part {
			dh := min(max(float64(v[2*i]), -0.7), 0.7)
			dy := float32(min(max(float64(v[2*i+1]), -0.5), 0.5) * l.h)
			c := slices.Clone(l.centre)
			for j := range c {
				c[j][1] += dy
			}
			out = append(out, seen{c, l.h * math.Exp(dh)})
		}
	}
	return out, nil
}

// reading is a line's text, its mean confidence, and where each character
// sits, in crop pixels. confs holds each character's confidence and is nil
// when reordering left no exact correspondence.
type reading struct {
	text      string
	conf      float64
	xs, confs []float64
}

// reader is one of Myna's line recognisers.
type reader struct {
	m               *onnx.Model
	chars           []string
	blank           int64
	height          int
	visual, classes bool
	styled          bool
	lex             *lexicon
	lm              *charLM // the CJK readers: look-alike and Hangul repairs
}

// openReader loads <name>.onnx and its vocabulary and settings from
// <meta>.json.
func openReader(dir, name, meta string) (*reader, error) {
	var info struct {
		Vocab  json.RawMessage `json:"vocab"`
		Height int             `json:"rec_height"`
		Labels string          `json:"labels"`
		Order  string          `json:"order"`
	}
	b, err := os.ReadFile(filepath.Join(dir, meta+".json"))
	if err == nil {
		err = json.Unmarshal(b, &info)
	}
	if err != nil {
		return nil, fmt.Errorf("myna: %s.json: %w", meta, err)
	}
	var vocab struct {
		Chars json.RawMessage `json:"chars"`
		Blank int64           `json:"blank"`
	}
	raw := []byte(info.Vocab)
	var quoted string
	if json.Unmarshal(raw, &quoted) == nil {
		raw = []byte(quoted)
	}
	if err := json.Unmarshal(raw, &vocab); err != nil {
		return nil, fmt.Errorf("myna: %s.json: vocab: %w", meta, err)
	}
	r := &reader{blank: vocab.Blank, height: info.Height, visual: info.Order == "visual", classes: info.Labels == "classes-v1"}
	if r.height == 0 {
		r.height = cropHeight
	}
	var one string
	if json.Unmarshal(vocab.Chars, &one) == nil {
		for _, c := range one {
			r.chars = append(r.chars, string(c))
		}
	} else if err := json.Unmarshal(vocab.Chars, &r.chars); err != nil {
		return nil, fmt.Errorf("myna: %s.json: chars: %w", meta, err)
	}
	if r.m, err = onnx.LoadFile(filepath.Join(dir, name+".onnx")); err != nil {
		return nil, err
	}
	r.styled = slices.ContainsFunc(r.m.Inputs, func(v onnx.IOInfo) bool { return v.Name == "style" })
	return r, nil
}

// batches groups crops of similar width, narrowest first.
func batches(crops []cv.Plane) [][]int {
	order := make([]int, len(crops))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int { return crops[a].W - crops[b].W })
	var out [][]int
	for i := 0; i < len(order); {
		j := i + 1
		for j < len(order) && j-i < readBatch && crops[order[j]].W*(j-i+1)*cropHeight <= batchPixels {
			j++
		}
		out = append(out, order[i:j])
		i = j
	}
	return out
}

// read reads crops of the reader's height.
func (r *reader) read(crops []cv.Plane) ([]reading, error) {
	out := make([]reading, len(crops))
	for _, idx := range batches(crops) {
		widest := 0
		for _, i := range idx {
			widest = max(widest, crops[i].W)
		}
		w, h := (widest+widthMultiple-1)/widthMultiple*widthMultiple, crops[idx[0]].H
		x := make([]float32, len(idx)*h*w)
		widths := make([]int64, len(idx))
		for j, i := range idx {
			c := crops[i]
			widths[j] = int64(c.W)
			for y := range h {
				copy(x[(j*h+y)*w:], c.Pix[y*c.W:(y+1)*c.W])
			}
		}
		feed := map[string]*onnx.Tensor{"x": onnx.FromFloats(x, len(idx), 1, h, w), "widths": onnx.FromInts(widths, len(idx))}
		if r.styled {
			style := make([]float32, len(idx))
			for j := range style {
				style[j] = 1
			}
			feed["style"] = onnx.FromFloats(style, len(idx))
		}
		res, err := r.m.Run(feed)
		if err != nil {
			return nil, err
		}
		ids, conf, lengths := res["ids"], res["conf"].AsFloat(), res["lengths"].AsInt()
		n := ids.Shape[1]
		id := ids.AsInt()
		for j, i := range idx {
			valid, step := min(int(lengths[j]), n), float64(w)/float64(max(n, 1))
			g := r.decode(id[j*n:][:valid], conf[j*n:], step)
			if r.lm != nil && len(g.chars) > 0 {
				k := res["topv"].Shape[2]
				f := frames{nil, res["topv"].AsFloat()[j*n*k : (j+1)*n*k], res["topi"].AsInt()[j*n*k : (j+1)*n*k], k}
				r.lm.fix(&g, f, r.chars)
				repairHangul(&g, f, r.chars)
			}
			out[i] = r.finish(g.chars, g.confs, g.xs)
			if r.lex != nil && out[i].text != "" && r.lex.needs(out[i].text, out[i].confs) {
				k := res["topv"].Shape[2]
				f := frames{res["blank"].AsFloat()[j*n:], res["topv"].AsFloat()[j*n*k:], res["topi"].AsInt()[j*n*k:], k}
				out[i] = r.rescore(out[i], f, valid, step)
			}
		}
	}
	return out, nil
}

// decode collapses one line's best classes; step is a frame's width in crop
// pixels.
func (r *reader) decode(ids []int64, conf []float32, step float64) (g glyphs) {
	prev := int64(-1)
	for t, k := range ids {
		if k != prev && k != r.blank {
			c := ""
			if k > 0 && int(k) <= len(r.chars) {
				c = r.chars[k-1]
			}
			g.chars, g.frames = append(g.chars, c), append(g.frames, t)
			g.confs, g.xs = append(g.confs, float64(conf[t])), append(g.xs, (float64(t)+0.5)*step)
		}
		prev = k
	}
	return g
}

// rescore is the line as the lexicon reads it, at the same confidence.
func (r *reader) rescore(was reading, f frames, n int, step float64) reading {
	em, changed := r.lex.fix(f, n)
	if !changed {
		return was
	}
	chars := make([]string, len(em))
	confs, xs := make([]float64, len(em)), make([]float64, len(em))
	for i, e := range em {
		chars[i], xs[i] = r.lex.char(e.class), (float64(e.frame)+0.5)*step
	}
	out := r.finish(chars, confs, xs)
	out.conf = was.conf
	out.confs = make([]float64, len([]rune(out.text)))
	for i := range out.confs {
		out.confs[i] = was.conf
	}
	return out
}

// finish puts emitted characters in reading order.
func (r *reader) finish(chars []string, confs, xs []float64) reading {
	sum := 0.0
	for _, c := range confs {
		sum += c
	}
	out := reading{conf: sum / float64(max(len(confs), 1)), confs: confs, xs: xs}
	emitted := ""
	for _, c := range chars {
		emitted += c
	}
	if r.classes {
		out.text, out.xs = labelText(chars, xs, r.visual)
	} else {
		out.text = emitted
	}
	if out.text != emitted {
		at := map[float64]float64{}
		for i, x := range xs {
			at[x] = confs[i]
		}
		out.confs = nil
		moved := make([]float64, 0, len(out.xs))
		for _, x := range out.xs {
			if c, ok := at[x]; ok {
				moved = append(moved, c)
			}
		}
		if len(moved) == len(out.xs) && len(moved) == len([]rune(out.text)) {
			out.confs = moved
		}
	}
	return out
}
