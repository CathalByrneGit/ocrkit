package pleias

import (
	"fmt"
	"os"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Model is a loaded rel2 model and its glyph embedding. It is safe for
// concurrent use; runs are serialised.
type Model struct {
	net  *onnx.Model
	gemb []float32
	dim  int
	mu   sync.Mutex
}

// Load reads rel2.onnx and rel2_gemb.npy.
func Load(rel2Path, gembPath string) (*Model, error) {
	b, err := os.ReadFile(rel2Path)
	if err != nil {
		return nil, err
	}
	net, err := onnx.Load(b)
	if err != nil {
		return nil, fmt.Errorf("rel2: %w", err)
	}
	if len(net.Inputs) != 4 || len(net.Outputs) < 10 {
		return nil, fmt.Errorf("rel2: unexpected model (%d inputs, %d outputs)", len(net.Inputs), len(net.Outputs))
	}
	f, err := os.Open(gembPath)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	gemb, shape, err := ReadNpy(f)
	if err != nil {
		return nil, fmt.Errorf("rel2_gemb: %w", err)
	}
	if len(shape) != 2 || shape[0] != nBuckets {
		return nil, fmt.Errorf("rel2_gemb: shape %v, want [%d, dim]", shape, nBuckets)
	}
	return &Model{net: net, gemb: gemb, dim: shape[1]}, nil
}

func flat(rows [][]float32, w int) []float32 {
	out := make([]float32, 0, len(rows)*w)
	for _, r := range rows {
		out = append(out, r...)
	}
	return out
}

// run feeds rel2 the features f [n][34] and glyph embeddings ge [n][dim];
// the recogniser embeddings are zeros, flagged absent.
func (m *Model) run(f, ge [][]float32) (*outputs, error) {
	n := len(f)
	in := m.net.Inputs
	embDim := m.dim
	if d := in[2].Dims; len(d) == 3 && d[2].Value > 0 {
		embDim = int(d[2].Value)
	}
	res, err := m.net.Run(map[string]*onnx.Tensor{
		in[0].Name: onnx.FromFloats(flat(f, nFeat), 1, n, nFeat),
		in[1].Name: onnx.FromFloats(flat(ge, m.dim), 1, n, m.dim),
		in[2].Name: onnx.NewFloat(1, n, embDim),
		in[3].Name: onnx.NewFloat(1, n),
	})
	if err != nil {
		return nil, fmt.Errorf("rel2: %w", err)
	}
	get := func(k int) ([][]float32, error) {
		t := res[m.net.Outputs[k].Name]
		if t == nil || t.DType != onnx.Float32 || len(t.Shape) != 3 || t.Shape[0] != 1 || t.Shape[1] != n {
			return nil, fmt.Errorf("rel2: output %s has an unexpected shape", m.net.Outputs[k].Name)
		}
		w := t.Shape[2]
		out := make([][]float32, n)
		for i := range out {
			out[i] = t.F[i*w : (i+1)*w]
		}
		return out, nil
	}
	o := &outputs{}
	for k, dst := range map[int]*[][]float32{2: &o.Same, 3: &o.Cell, 4: &o.Cls, 5: &o.Row, 6: &o.Col, 8: &o.CSpan, 9: &o.RSpan} {
		if *dst, err = get(k); err != nil {
			return nil, err
		}
	}
	return o, nil
}
