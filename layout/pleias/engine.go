package pleias

import (
	"fmt"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Engine reads pages as Pleias-OCR's PleiasOCR.predict_image does.
type Engine struct {
	b   *Bundle
	cfg Config
}

// run feeds the model named key and returns its outputs in model order.
func (e *Engine) run(key string, in ...*onnx.Tensor) ([]*onnx.Tensor, error) {
	m, err := e.b.model(key)
	if err != nil {
		return nil, err
	}
	if len(in) != len(m.Inputs) {
		return nil, fmt.Errorf("pleias %s: %d inputs, model takes %d", key, len(in), len(m.Inputs))
	}
	feed := make(map[string]*onnx.Tensor, len(in))
	for i, t := range in {
		feed[m.Inputs[i].Name] = t
	}
	res, err := m.Run(feed)
	if err != nil {
		return nil, fmt.Errorf("pleias %s: %w", key, err)
	}
	out := make([]*onnx.Tensor, len(m.Outputs))
	for i, o := range m.Outputs {
		if out[i] = res[o.Name]; out[i] == nil {
			return nil, fmt.Errorf("pleias %s: no output %s", key, o.Name)
		}
	}
	return out, nil
}
