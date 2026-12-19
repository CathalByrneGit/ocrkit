package ocr

import (
	"bufio"
	"bytes"
	"math"
	"sort"
	"strings"
	"sync"

	onnx "github.com/ocrkit/goonnx"
)

// Recognizer reads text from cropped line images with a CTC ONNX model.
type Recognizer struct {
	model   *onnx.Model
	chars   []string // index 0 is the CTC blank
	height  int
	batch   int
	workers int
}

// RecOptions configures recognition.
type RecOptions struct {
	Height  int // model input height (default: from model, else 48)
	Batch   int // crops per inference batch (default 6)
	Workers int // concurrent batches (default 2)
}

// LoadDict parses a one-character-per-line dictionary. A trailing space
// class is appended (PaddleOCR use_space_char).
func LoadDict(data []byte) []string {
	chars := []string{""}
	sc := bufio.NewScanner(bytes.NewReader(data))
	for sc.Scan() {
		line := strings.TrimRight(sc.Text(), "\r\n")
		chars = append(chars, line)
	}
	return append(chars, " ")
}

func NewRecognizer(m *onnx.Model, dict []string, opts RecOptions) *Recognizer {
	h := opts.Height
	if h == 0 {
		if len(m.Inputs) > 0 && len(m.Inputs[0].Dims) == 4 && m.Inputs[0].Dims[2].Value > 0 {
			h = int(m.Inputs[0].Dims[2].Value)
		} else {
			h = 48
		}
	}
	if opts.Batch == 0 {
		opts.Batch = 6
	}
	if opts.Workers == 0 {
		opts.Workers = 2
	}
	return &Recognizer{model: m, chars: dict, height: h, batch: opts.Batch, workers: opts.Workers}
}

// RecResult is the text recognised from one crop.
type RecResult struct {
	Text       string
	Confidence float32
	// CharPos holds, per output rune, the horizontal centre of the character
	// as a fraction [0,1] of the crop width.
	CharPos []float64
}

// Recognize processes crops (any order) and returns results in input order.
func (r *Recognizer) Recognize(crops []*RGB) ([]RecResult, error) {
	res := make([]RecResult, len(crops))
	order := make([]int, len(crops))
	for i := range order {
		order[i] = i
	}
	ratio := func(i int) float64 { return float64(crops[i].W) / float64(crops[i].H) }
	sort.Slice(order, func(a, b int) bool { return ratio(order[a]) < ratio(order[b]) })
	var batches [][]int
	for i := 0; i < len(order); i += r.batch {
		batches = append(batches, order[i:min(i+r.batch, len(order))])
	}
	var wg sync.WaitGroup
	var mu sync.Mutex
	var firstErr error
	sem := make(chan struct{}, r.workers)
	for _, b := range batches {
		b := b
		wg.Add(1)
		sem <- struct{}{}
		go func() {
			defer wg.Done()
			defer func() { <-sem }()
			out, err := r.runBatch(crops, b)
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

func (r *Recognizer) runBatch(crops []*RGB, idx []int) ([]RecResult, error) {
	H := r.height
	maxRatio := 320.0 / 48.0
	for _, i := range idx {
		maxRatio = math.Max(maxRatio, float64(crops[i].W)/float64(crops[i].H))
	}
	W := int(float64(H) * maxRatio)
	x := onnx.NewFloat(len(idx), 3, H, W)
	widths := make([]int, len(idx))
	for k, i := range idx {
		c := crops[i]
		rw := min(W, int(math.Ceil(float64(H)*float64(c.W)/float64(c.H))))
		rw = max(rw, 1)
		widths[k] = rw
		small := c.Resize(rw, H)
		base := k * 3 * H * W
		for y := 0; y < H; y++ {
			for xx := 0; xx < rw; xx++ {
				p := (y*rw + xx) * 3
				for ch := 0; ch < 3; ch++ {
					v := float32(small.Pix[p+(2-ch)])/255*2 - 1 // BGR, (x/255-0.5)/0.5
					x.F[base+ch*H*W+y*W+xx] = v
				}
			}
		}
	}
	out, err := r.model.Run(map[string]*onnx.Tensor{r.model.Inputs[0].Name: x})
	if err != nil {
		return nil, err
	}
	pred := out[r.model.Outputs[0].Name] // [B, T, C]
	T, C := pred.Shape[1], pred.Shape[2]
	results := make([]RecResult, len(idx))
	for k := range idx {
		p := pred.F[k*T*C : (k+1)*T*C]
		results[k] = r.ctcDecode(p, T, C, float64(W)/float64(widths[k]))
	}
	return results, nil
}

func (r *Recognizer) ctcDecode(p []float32, T, C int, widthScale float64) RecResult {
	var sb strings.Builder
	var confSum float64
	var n int
	var pos []float64
	prev := -1
	for t := 0; t < T; t++ {
		row := p[t*C : (t+1)*C]
		best, bi := row[0], 0
		for c := 1; c < C; c++ {
			if row[c] > best {
				best, bi = row[c], c
			}
		}
		if bi != 0 && bi != prev && bi < len(r.chars) {
			s := r.chars[bi]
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
