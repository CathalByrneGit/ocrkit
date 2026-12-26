package ocria

import (
	"math"
	"sort"
	"strings"
	"unicode"

	onnx "github.com/CathalByrneGit/goonnx"
)

const (
	recH      = 32
	recStride = 4
	recMaxW   = 1280
	bucketW   = 128
	recBatch  = 32

	routerW     = 512
	routerBatch = 64
)

// The recogniser groups, in the router's order.
var groups = [4]string{"latin", "cjk", "rtl", "world"}

// linePrep greys a crop and scales it to height h.
func linePrep(crop *img, h int, xscale float64, minW, maxW int) *img {
	g := crop.gray()
	nw := int(math.RoundToEven(float64(g.w) * float64(h) * xscale / float64(max(g.h, 1))))
	nw = min(max(nw, minW), maxW)
	if g.h > h {
		return resizeArea(g, nw, h)
	}
	return resizeLinear(g, nw, h)
}

// read is one recognised line: its text, mean confidence, and each word's
// extent as fractions of the line.
type read struct {
	text  string
	conf  float32
	words [][2]float32
}

type recognizer struct {
	m         *onnx.Model
	chars     []string
	visualRTL bool
	inputH    int
	xscale    float64
	maxW      int
	stride    int
}

func (r *recognizer) init() error {
	res, err := r.run([]float32{}, 1, 64)
	if err != nil {
		return err
	}
	r.stride = 64 / max(res["ids"].Shape[1], 1)
	scale := math.Max(float64(r.inputH)*r.xscale/recH, 1)
	r.maxW = max(int(math.Ceil(recMaxW*scale)), recMaxW)
	return nil
}

// run runs n lines of width w; an empty x stands for a white one.
func (r *recognizer) run(x []float32, n, w int) (map[string]*onnx.Tensor, error) {
	if len(x) == 0 {
		x = make([]float32, n*r.inputH*w)
		for i := range x {
			x[i] = 1
		}
	}
	return r.m.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, n, 1, r.inputH, w)})
}

func (r *recognizer) read(crops []*img) ([]read, error) {
	lines := make([]*img, len(crops))
	order := make([]int, len(crops))
	for i, c := range crops {
		lines[i] = linePrep(c, r.inputH, r.xscale, recStride*2, r.maxW)
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool { return lines[order[i]].w < lines[order[j]].w })
	out := make([]read, len(crops))
	for at := 0; at < len(order); at += recBatch {
		idx := order[at:min(at+recBatch, len(order))]
		maxw := 0
		for _, i := range idx {
			maxw = max(maxw, lines[i].w)
		}
		w := (maxw + bucketW - 1) / bucketW * bucketW
		x := make([]float32, len(idx)*r.inputH*w)
		for i := range x {
			x[i] = 1
		}
		for j, i := range idx {
			l := lines[i]
			for y := range r.inputH {
				row := x[(j*r.inputH+y)*w:]
				for xx := range l.w {
					row[xx] = float32(float64(l.pix[y*l.w+xx])/127.5 - 1)
				}
			}
		}
		res, err := r.run(x, len(idx), w)
		if err != nil {
			return nil, err
		}
		ids, conf := res["ids"].AsInt(), res["conf"].AsFloat()
		all := res["ids"].Shape[1]
		for j, i := range idx {
			out[i] = r.decode(ids[j*all:][:all], conf[j*all:][:all], lines[i].w)
		}
	}
	return out, nil
}

// decode collapses the CTC frames of a line w pixels wide.
func (r *recognizer) decode(ids []int64, conf []float32, w int) read {
	t := min(w/r.stride, len(ids))
	var text strings.Builder
	var sum float64
	var n int
	var spans [][2]int
	inWord := false
	prev := int64(0)
	for k := range t {
		c := ids[k]
		if c != 0 && c != prev {
			if c >= 1 && int(c-1) < len(r.chars) {
				s := r.chars[c-1]
				text.WriteString(s)
				switch {
				case strings.TrimFunc(s, unicode.IsSpace) == "":
					inWord = false
				case inWord:
					spans[len(spans)-1][1] = k
				default:
					spans = append(spans, [2]int{k, k})
					inWord = true
				}
			}
			sum += float64(conf[k])
			n++
		}
		prev = c
	}
	out := read{text: text.String()}
	if n > 0 {
		out.conf = float32(sum / float64(n))
	}
	if r.visualRTL && strings.ContainsFunc(out.text, isRTL) {
		out.text = visualToLogical(out.text)
		return out
	}
	wl, px := float32(max(w, 1)), float32(r.stride)
	for _, s := range spans {
		x0 := max(float32(float32(s[0])*px)-px, 0) / wl
		x1 := min(float32(float32(s[1]+1)*px)+px, wl) / wl
		out.words = append(out.words, [2]float32{x0, x1})
	}
	return out
}

func isRTL(c rune) bool { return c >= 0x0590 && c <= 0x08ff || c >= 0xfb1d && c <= 0xfeff }

type router struct{ m *onnx.Model }

func softmax4(z []float32) []float32 {
	m := z[0]
	for _, v := range z[1:] {
		m = max(m, v)
	}
	out := make([]float32, len(z))
	var s float32
	for i, v := range z {
		out[i] = float32(math.Exp(float64(v - m)))
		s += out[i]
	}
	for i := range out {
		out[i] /= s
	}
	return out
}

// probs gives each crop's script group and orientation probabilities.
func (r *router) probs(crops []*img) (gp, op [][4]float32, err error) {
	for at := 0; at < len(crops); at += routerBatch {
		part := crops[at:min(at+routerBatch, len(crops))]
		x := make([]float32, len(part)*recH*routerW)
		for j, c := range part {
			g := linePrep(c, recH, 1, 8, math.MaxInt)
			for y := range recH {
				for xx := range routerW { // tiled across the router's width
					x[(j*recH+y)*routerW+xx] = float32(g.pix[y*g.w+xx%g.w])/127.5 - 1
				}
			}
		}
		res, err := r.m.Run(map[string]*onnx.Tensor{"x": onnx.FromFloats(x, len(part), 1, recH, routerW)})
		if err != nil {
			return nil, nil, err
		}
		g, f := res["group"].F, res["flip"].F
		dim := max(len(f)/len(part), 2)
		for j := range part {
			p := softmax4(g[j*4 : j*4+4])
			gp = append(gp, [4]float32(p))
			o := softmax4(f[j*dim : j*dim+dim])
			if dim == 4 {
				op = append(op, [4]float32(o))
			} else {
				op = append(op, [4]float32{o[0], 0, o[1], 0})
			}
		}
	}
	return gp, op, nil
}

func argmax4(v [4]float64) int {
	best := 0
	for i := 1; i < 4; i++ {
		if v[i] > v[best] {
			best = i
		}
	}
	return best
}

// routing is the router's verdict on a page's lines.
type routing struct {
	groups        []int
	flip          bool
	share, orient [4]float64
}

func (r *router) route(crops []*img) (routing, error) {
	const override, minAspect, flipMinLines = float32(0.9), 4.0, 3
	const flipVote, otherShare = 0.7, 0.65
	out := routing{orient: [4]float64{1, 0, 0, 0}}
	if len(crops) == 0 {
		return out, nil
	}
	gp, op, err := r.probs(crops)
	if err != nil {
		return out, err
	}
	out.orient = [4]float64{}
	wsum := 0.0
	for _, c := range crops {
		wsum += float64(c.w)
	}
	for i, c := range crops {
		for k := range 4 {
			out.share[k] += float64(float64(gp[i][k]) * float64(c.w))
			out.orient[k] += float64(float64(op[i][k]) * float64(c.w))
		}
	}
	for k := range 4 {
		out.share[k] /= wsum
		out.orient[k] /= wsum
	}
	dom := argmax4(out.share)
	if dom != 0 && out.share[dom] <= otherShare {
		dom = 0
	}
	for i, c := range crops {
		p := gp[i]
		own := argmax4([4]float64{float64(p[0]), float64(p[1]), float64(p[2]), float64(p[3])})
		g := dom
		if own != dom && max(p[0], p[1], p[2], p[3]) > override && float64(c.w) >= minAspect*float64(c.h) {
			g = own
		}
		out.groups = append(out.groups, g)
	}
	out.flip = len(crops) >= flipMinLines && out.orient[2] > flipVote
	return out, nil
}
