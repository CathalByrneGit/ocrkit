package pleias

// rec.py's handwriting side: the specialist CTC readers, one per script
// group. The core bundle has the Latin one; Pleias-OCR-Extended adds the
// rest.

import (
	"errors"
	"math"
	"sort"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// handModel names each script group's handwriting model (rec_hw_<name>)
// and vocabulary (hw_<name>).
var handModel = map[string]string{"base": "latin", "cjk": "cjk", "rtl": "rtl", "world": "world"}

// handPage says how a page's lines are to be treated as handwriting.
type handPage struct {
	forced bool
	page   bool          // lines are LineNet's
	crops  map[int]*gray // LineNet's prepared crop of each line
}

func (e *Engine) hasHand() bool {
	for _, name := range handModel {
		if e.b.Has("rec_hw_" + name) {
			return true
		}
	}
	return false
}

// handPrep is _hw_prep: pad by 9% of the height, then 64 px high.
func handPrep(g *gray) *gray {
	pad := roundEven(0.09 * float64(g.H))
	p := newGray(g.W+2*pad, g.H+2*pad)
	for y := 0; y < p.H; y++ {
		for x := 0; x < p.W; x++ {
			p.Pix[y*p.W+x] = g.at(min(g.W-1, max(0, x-pad)), min(g.H-1, max(0, y-pad)))
		}
	}
	return resizeArea(p, min(4096, max(8, roundEven(float64(p.W)*64/float64(p.H)))), 64)
}

// stripSub is _strip_crop: the tightened strip box, or the whole image when
// that leaves too little.
func stripSub(g *gray, b ocr.Rect) *gray {
	t := tightenStripBox(g, b)
	x0, y0 := max(0, roundEven(t.X0)), max(0, roundEven(t.Y0))
	x1, y1 := min(g.W, roundEven(t.X1)), min(g.H, roundEven(t.Y1))
	if x1 <= x0 || y1 <= y0 || (x1-x0)*(y1-y0) < 64 {
		return g
	}
	s := newGray(x1-x0, y1-y0)
	for y := 0; y < s.H; y++ {
		copy(s.Pix[y*s.W:(y+1)*s.W], g.Pix[(y0+y)*g.W+x0:])
	}
	return s
}

// readHand reads prepared crops with a group's handwriting reader, batched
// by width.
func (e *Engine) readHand(group string, crops []*gray) ([]read, error) {
	name := handModel[group]
	chars := e.b.Vocabs["hw_"+name]
	if len(chars) == 0 {
		return nil, errors.New("pleias bundle: no vocabulary hw_" + name)
	}
	batch := 32
	if group == "cjk" {
		batch = 12
	}
	order := make([]int, len(crops))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return crops[order[a]].W < crops[order[b]].W })
	out := make([]read, len(crops))
	for k := 0; k < len(order); k += batch {
		idx := order[k:min(k+batch, len(order))]
		sel := make([]*gray, len(idx))
		for j, i := range idx {
			sel[j] = crops[i]
		}
		x, ws, W := makeBatch(sel)
		res, err := e.run("rec_hw_"+name, onnx.FromFloats(x, len(sel), 1, 64, W), onnx.FromInts(ws, len(sel)))
		if err != nil {
			return nil, err
		}
		lg, ln := res[0], res[1].AsInt()
		T, C := lg.Shape[1], lg.Shape[2]
		for j, i := range idx {
			text, conf := ctcGreedy(lg.F[j*T*C:(j+1)*T*C], int(ln[j]), C, chars)
			if group == "rtl" {
				text = visualRTL(text)
			}
			out[i] = read{Text: text, HW: true, Conf: math.Min(conf, 1)}
		}
	}
	return out, nil
}
