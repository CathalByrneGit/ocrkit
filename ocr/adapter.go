package ocr

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"unicode/utf8"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Adapter describes how images are fed to a model and how its output is
// read. Every field defaults to "auto": worked out from the model's input
// and output shapes, its metadata and any config file shipped with it.
// Set a field to override what auto-detection got wrong.
type Adapter struct {
	Norm   string    `json:"norm,omitempty"`   // auto, paddle ((x/255-0.5)/0.5), imagenet, unit (x/255), raw (0-255), custom
	Mean   []float32 `json:"mean,omitempty"`   // with norm=custom, on the x/255 scale
	Std    []float32 `json:"std,omitempty"`    //
	Color  string    `json:"color,omitempty"`  // auto, bgr, rgb, gray
	Blank  string    `json:"blank,omitempty"`  // recognition: auto, first, last (CTC blank class)
	Resize string    `json:"resize,omitempty"` // recognition: auto, pad, stretch
	Words  string    `json:"words,omitempty"`  // recognition: auto, on (split lines into words first), off
}

func auto(s string) bool { return s == "" || s == "auto" }

// Norms names the normalisation presets. invert is 1-x/255: dark ink becomes
// high values (Pleias-OCR and other models trained on inverted pages).
var Norms = []string{"auto", "paddle", "imagenet", "unit", "invert", "raw"}

func normPreset(name string) (mean, std [3]float32, ok bool) {
	switch name {
	case "paddle", "signed":
		return [3]float32{0.5, 0.5, 0.5}, [3]float32{0.5, 0.5, 0.5}, true
	case "imagenet":
		return [3]float32{0.485, 0.456, 0.406}, [3]float32{0.229, 0.224, 0.225}, true
	case "unit":
		return [3]float32{}, [3]float32{1, 1, 1}, true
	case "raw":
		return [3]float32{}, [3]float32{1.0 / 255, 1.0 / 255, 1.0 / 255}, true
	case "invert":
		return [3]float32{1, 1, 1}, [3]float32{-1, -1, -1}, true
	}
	return mean, std, false
}

// ModelConfig is what a model's companion config file (config.json, a YAML
// card) or its ONNX metadata says about it.
type ModelConfig struct {
	Vocab      []string // characters, without blank
	Mean, Std  []float32
	InputShape []int // C, H, W
	Source     string
}

// ParseConfig reads vocab, mean/std and input shape from JSON or YAML-ish
// config text. Unknown formats return an empty config.
func ParseConfig(data []byte) ModelConfig { return ParseConfigFor(data, "") }

// ParseConfigFor is ParseConfig for the model file named model. A JSON
// file that holds one character list per model ({"base": [...], "cjk":
// [...]}, as Pleias-OCR ships) gives the list whose key matches the model
// name: "rec_base.onnx" picks "base".
func ParseConfigFor(data []byte, model string) ModelConfig {
	var cfg ModelConfig
	var list []string
	if json.Unmarshal(data, &list) == nil && len(list) > 0 {
		return ModelConfig{Vocab: list}
	}
	var lists map[string][]string
	if json.Unmarshal(data, &lists) == nil && len(lists) > 0 {
		if k := pickList(lists, model); k != "" {
			return ModelConfig{Vocab: lists[k], Source: "config file (" + k + ")"}
		}
		return cfg
	}
	var m map[string]any
	if json.Unmarshal(data, &m) == nil {
		flat := map[string]any{}
		var walk func(map[string]any)
		walk = func(m map[string]any) {
			for k, v := range m {
				if sub, ok := v.(map[string]any); ok {
					walk(sub)
					continue
				}
				if _, seen := flat[strings.ToLower(k)]; !seen {
					flat[strings.ToLower(k)] = v
				}
			}
		}
		walk(m)
		for _, k := range vocabKeys {
			switch v := flat[k].(type) {
			case string:
				cfg.Vocab = splitVocab(v)
			case []any:
				for _, x := range v {
					if s, ok := x.(string); ok {
						cfg.Vocab = append(cfg.Vocab, s)
					}
				}
			}
			if len(cfg.Vocab) > 0 {
				break
			}
		}
		cfg.Mean, cfg.Std = floats(flat["mean"]), floats(flat["std"])
		for _, f := range floats(flat["input_shape"]) {
			cfg.InputShape = append(cfg.InputShape, int(f))
		}
		return cfg
	}
	// YAML: flat "key: value" lines, plus a block list under a vocab key
	// (PaddleX's PostProcess.character_dict).
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	listIndent := -1 // indentation of the vocab key whose list is being read
	for sc.Scan() {
		line := sc.Text()
		if listIndent >= 0 {
			trimmed := strings.TrimLeft(line, " ")
			indent := len(line) - len(trimmed)
			if item, ok := strings.CutPrefix(trimmed, "- "); ok && indent >= listIndent {
				cfg.Vocab = append(cfg.Vocab, yamlScalar(item))
				continue
			}
			if trimmed == "-" && indent >= listIndent {
				continue // an empty item: null
			}
			listIndent = -1
		}
		k, v, ok := strings.Cut(strings.TrimSpace(line), ":")
		if !ok {
			continue
		}
		k, v = strings.ToLower(strings.TrimSpace(k)), strings.TrimSpace(v)
		if i := strings.Index(v, " #"); i >= 0 && !strings.HasPrefix(v, `"`) {
			v = strings.TrimSpace(v[:i])
		}
		for _, vk := range vocabKeys {
			if k == vk && len(cfg.Vocab) == 0 && v == "" {
				listIndent = len(line) - len(strings.TrimLeft(line, " "))
				continue
			}
			if k == vk && len(cfg.Vocab) == 0 {
				if uq, err := strconv.Unquote(v); err == nil {
					v = uq
				} else {
					v = strings.Trim(v, `'`)
				}
				cfg.Vocab = splitVocab(v)
			}
		}
		switch k {
		case "mean":
			cfg.Mean = yamlFloats(v)
		case "std":
			cfg.Std = yamlFloats(v)
		case "input_shape":
			for _, f := range yamlFloats(v) {
				cfg.InputShape = append(cfg.InputShape, int(f))
			}
		}
	}
	return cfg
}

// pickList chooses the per-model list for a model file name: an exact key,
// the name minus a role prefix (rec_, recognition_), or the longest key the
// name ends with. With one list, that one.
func pickList(lists map[string][]string, model string) string {
	stem := strings.ToLower(model)
	if i := strings.LastIndexAny(stem, "/\\"); i >= 0 {
		stem = stem[i+1:]
	}
	stem = strings.TrimSuffix(stem, ".onnx")
	cands := []string{stem}
	for _, p := range []string{"rec_", "recognition_", "rec-", "recognizer_"} {
		if strings.HasPrefix(stem, p) {
			cands = append(cands, strings.TrimPrefix(stem, p))
		}
	}
	for _, c := range cands {
		for k := range lists {
			if strings.EqualFold(k, c) {
				return k
			}
		}
	}
	best := ""
	for k := range lists {
		if strings.HasSuffix(stem, strings.ToLower(k)) && len(k) > len(best) {
			best = k
		}
	}
	if best == "" && len(lists) == 1 {
		for k := range lists {
			best = k
		}
	}
	return best
}

var vocabKeys = []string{"character", "characters", "character_set", "charset", "vocab", "alphabet", "chars", "character_dict"}

// yamlScalar reads one plain, single-quoted (quotes doubled) or
// double-quoted (backslash escapes) YAML scalar.
func yamlScalar(v string) string {
	v = strings.TrimRight(v, " \t\r")
	switch {
	case len(v) >= 2 && v[0] == '\'' && v[len(v)-1] == '\'':
		return strings.ReplaceAll(v[1:len(v)-1], "''", "'")
	case len(v) >= 2 && v[0] == '"' && v[len(v)-1] == '"':
		if uq, err := strconv.Unquote(v); err == nil {
			return uq
		}
		return v[1 : len(v)-1]
	}
	return v
}

func splitVocab(s string) []string {
	if strings.Contains(s, "\n") {
		return LoadDictLines([]byte(s))
	}
	out := make([]string, 0, utf8.RuneCountInString(s))
	for _, r := range s {
		out = append(out, string(r))
	}
	return out
}

func floats(v any) []float32 {
	arr, ok := v.([]any)
	if !ok {
		return nil
	}
	var out []float32
	for _, x := range arr {
		if f, ok := x.(float64); ok {
			out = append(out, float32(f))
		}
	}
	return out
}

func yamlFloats(v string) []float32 {
	v = strings.Trim(v, "[] ")
	var out []float32
	for _, p := range strings.Split(v, ",") {
		if f, err := strconv.ParseFloat(strings.TrimSpace(p), 32); err == nil {
			out = append(out, float32(f))
		}
	}
	return out
}

// LoadDictLines reads a character list: one entry per line, or a single
// line holding every character ("0123456789abc…").
func LoadDictLines(data []byte) []string {
	var lines []string
	sc := bufio.NewScanner(bytes.NewReader(data))
	sc.Buffer(make([]byte, 1<<20), 1<<24)
	for sc.Scan() {
		lines = append(lines, strings.TrimRight(sc.Text(), "\r\n"))
	}
	for len(lines) > 0 && lines[len(lines)-1] == "" {
		lines = lines[:len(lines)-1]
	}
	if len(lines) == 1 && utf8.RuneCountInString(lines[0]) > 1 {
		return splitVocab(lines[0])
	}
	return lines
}

// metadataConfig reads a vocabulary from ONNX metadata_props (RapidOCR and
// newer paddle2onnx exports store it under "character").
func metadataConfig(md map[string]string) ModelConfig {
	for _, k := range vocabKeys {
		if v := md[k]; v != "" {
			return ModelConfig{Vocab: splitVocab(v), Source: "model metadata"}
		}
	}
	return ModelConfig{}
}

// inputLayout reads layout, channels and fixed H/W (0 when dynamic) from a
// rank-4 image input.
func inputLayout(m *onnx.Model) (nhwc bool, ch, h, w int, err error) {
	if len(m.Inputs) == 0 || len(m.Inputs[0].Dims) != 4 {
		return false, 0, 0, 0, fmt.Errorf("expects an image input of rank 4, got %v", dimsString(m))
	}
	d := m.Inputs[0].Dims
	v := func(i int) int { return int(d[i].Value) }
	switch {
	case v(1) == 1 || v(1) == 3:
		return false, v(1), v(2), v(3), nil
	case v(3) == 1 || v(3) == 3:
		return true, v(3), v(1), v(2), nil
	}
	return false, 3, v(2), v(3), nil // unknown channels: assume NCHW RGB
}

func dimsString(m *onnx.Model) string {
	if len(m.Inputs) == 0 {
		return "no inputs"
	}
	var parts []string
	for _, d := range m.Inputs[0].Dims {
		if d.Value > 0 {
			parts = append(parts, strconv.Itoa(int(d.Value)))
		} else {
			parts = append(parts, "?")
		}
	}
	return "[" + strings.Join(parts, ",") + "]"
}

// feeder writes an RGB raster into a float tensor slot.
type feeder struct {
	nhwc      bool
	ch        int
	bgr       bool
	mean, std [3]float32
}

// pad is the normalised value of mid-grey, used for padding (0 with the
// paddle normalisation, as PaddleOCR pads).
func (f *feeder) pad(c int) float32 {
	if f.std[c] < 0 {
		return 0 // inverted input: pad with paper (0), as such models are trained
	}
	return (0.5 - f.mean[c]) / f.std[c]
}

// put writes img (already resized) at batch index b of a tensor whose
// spatial size is H×W, padding the rest with grey.
func (f *feeder) put(t *onnx.Tensor, b int, img *RGB, H, W int) {
	plane := H * W
	base := b * f.ch * plane
	for c := 0; c < f.ch; c++ {
		pv := f.pad(c)
		for y := 0; y < H; y++ {
			for x := 0; x < W; x++ {
				v := pv
				if x < img.W && y < img.H {
					p := (y*img.W + x) * 3
					var raw float32
					switch {
					case f.ch == 1:
						raw = (0.299*float32(img.Pix[p]) + 0.587*float32(img.Pix[p+1]) + 0.114*float32(img.Pix[p+2])) / 255
					case f.bgr:
						raw = float32(img.Pix[p+2-c]) / 255
					default:
						raw = float32(img.Pix[p+c]) / 255
					}
					v = (raw - f.mean[c]) / f.std[c]
				}
				if f.nhwc {
					t.F[base+(y*W+x)*f.ch+c] = v
				} else {
					t.F[base+c*plane+y*W+x] = v
				}
			}
		}
	}
}

func (f *feeder) tensor(n, H, W int) *onnx.Tensor {
	if f.nhwc {
		return onnx.NewFloat(n, H, W, f.ch)
	}
	return onnx.NewFloat(n, f.ch, H, W)
}

// newFeeder resolves colour and normalisation for a model.
func newFeeder(m *onnx.Model, a Adapter, cfg ModelConfig, defNorm string, defBGR bool) (*feeder, error) {
	nhwc, ch, _, _, err := inputLayout(m)
	if err != nil {
		return nil, err
	}
	f := &feeder{nhwc: nhwc, ch: ch, bgr: defBGR}
	switch a.Color {
	case "bgr":
		f.bgr = true
	case "rgb":
		f.bgr = false
	case "gray":
		f.ch = 1
	}
	if ch == 1 {
		f.ch = 1
	}
	switch {
	case a.Norm == "custom" || (auto(a.Norm) && len(cfg.Mean) > 0 && len(cfg.Std) > 0):
		mean, std := a.Mean, a.Std
		if a.Norm != "custom" {
			mean, std = cfg.Mean, cfg.Std
			if auto(a.Color) { // configs that state mean/std (docTR, timm) are RGB
				f.bgr = false
			}
		}
		for c := 0; c < 3; c++ {
			f.mean[c], f.std[c] = pick3(mean, c, 0), pick3(std, c, 1)
			if f.std[c] == 0 {
				f.std[c] = 1
			}
		}
	default:
		name := a.Norm
		if auto(name) {
			name = defNorm
		}
		mean, std, ok := normPreset(name)
		if !ok {
			return nil, fmt.Errorf("unknown normalisation %q (want one of %v or custom)", name, Norms)
		}
		f.mean, f.std = mean, std
	}
	return f, nil
}

func pick3(v []float32, i int, def float32) float32 {
	switch {
	case len(v) == 0:
		return def
	case i < len(v):
		return v[i]
	}
	return v[len(v)-1]
}
