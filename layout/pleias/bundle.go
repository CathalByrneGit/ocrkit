package pleias

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sync"

	onnx "github.com/CathalByrneGit/goonnx"
)

// Config holds the engine settings: the manifest's "defaults", with the
// fallbacks Pleias's Python uses (cfg.get(key, fallback)) for keys the
// manifest leaves out.
type Config struct {
	DetCanvas         [2]int   `json:"det_canvas"`
	DetLandscape      bool     `json:"det_landscape"`
	DetThr            float64  `json:"det_thr"`
	RegThr            float64  `json:"reg_thr"`
	RegClose          int      `json:"reg_close"`
	RegionClasses     []string `json:"region_classes"`
	Slant             bool     `json:"slant"`
	Vertical          float64  `json:"vertical"`
	DarkLine          bool     `json:"dark_line"`
	Adaptive          bool     `json:"adaptive"`
	AdaptiveCore      bool     `json:"adaptive_core"`
	AdaptiveTrig      float64  `json:"adaptive_trig"`
	AdaptiveMH        float64  `json:"adaptive_mh"`
	AdaptiveMax       int      `json:"adaptive_max"`
	AdaptiveDenseTrig float64  `json:"adaptive_dense_trig"`
	AdaptiveMHDense   float64  `json:"adaptive_mh_dense"`
	DetDenseThr       float64  `json:"det_dense_thr"`
	DetColRuleCut     bool     `json:"det_col_rule_cut"`
	Orient2Thr        float64  `json:"orient2_thr"`
	Orient2Vote       float64  `json:"orient2_vote"`
	Orient2MinLines   int      `json:"orient2_min_lines"`
	RouteWindow       int      `json:"route_window"`
	RouteMaxW         int      `json:"route_max_w"`
	HwdetT            float64  `json:"hwdet_t"`
	RelEmbDim         int      `json:"rel_emb_dim"`
	RelBefore         bool     `json:"rel_before"`
	RelSpans          bool     `json:"rel_spans"`
	RelComp           bool     `json:"rel_comp"`
	RelDecoder        string   `json:"rel_decoder"`
	SingleLineGuard   bool     `json:"single_line_guard"`
	FlCont            bool     `json:"fl_cont"`
	RecPix            int      `json:"rec_pix"`
	PregateThr        float64  `json:"pregate_thr"`
	AcceptThr         float64  `json:"accept_thr"`
	ProseSplice       bool     `json:"prose_splice"`
	NormDarkMicrofilm bool     `json:"norm_dark_microfilm"`
	RecEmptyFallback  bool     `json:"rec_empty_fallback"`
	BilingualRecheck  bool     `json:"bilingual_recheck"`
}

// defaultConfig is every fallback the Python's cfg.get calls use.
func defaultConfig() Config {
	return Config{
		DetCanvas: [2]int{1024, 768}, DetLandscape: true, DetThr: 0.5, RegThr: 0.5, RegClose: 15,
		Slant: true, Vertical: 3.0, Adaptive: true, AdaptiveCore: true, AdaptiveTrig: 12.0,
		AdaptiveMH: 18.0, AdaptiveMax: 2048, AdaptiveDenseTrig: 9.0, AdaptiveMHDense: 22.0,
		DetDenseThr: 0.60, DetColRuleCut: true, Orient2Thr: 0.9, Orient2Vote: 0.8, Orient2MinLines: 5,
		RouteWindow: 1, RouteMaxW: 512, HwdetT: 0.5, RelEmbDim: 128, RelBefore: true, RelSpans: true,
		RelComp: true, RelDecoder: "log_hjml", SingleLineGuard: true, FlCont: true, RecPix: 8192,
		PregateThr: 0.15, AcceptThr: 0.5, ProseSplice: true,
		NormDarkMicrofilm: true, RecEmptyFallback: true, BilingualRecheck: true,
	}
}

// Bundle is a Pleias-OCR model bundle: the directory holding manifest.json
// and the files it names. Models load on first use.
type Bundle struct {
	Dir    string
	Name   string
	Cfg    Config
	Vocabs map[string][]string

	files   map[string]string
	configs map[string]string
	mu      sync.Mutex
	loaded  map[string]*onnx.Model
	rel     *Model
}

// OpenBundle reads dir/manifest.json, or dir/onnx/manifest.json.
func OpenBundle(dir string) (*Bundle, error) {
	if _, err := os.Stat(filepath.Join(dir, "manifest.json")); err != nil {
		if _, err2 := os.Stat(filepath.Join(dir, "onnx", "manifest.json")); err2 == nil {
			dir = filepath.Join(dir, "onnx")
		}
	}
	raw, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		return nil, fmt.Errorf("pleias bundle: %w", err)
	}
	var man struct {
		Name     string            `json:"name"`
		Models   map[string]string `json:"models"`
		Configs  map[string]string `json:"configs"`
		Defaults json.RawMessage   `json:"defaults"`
	}
	if err := json.Unmarshal(raw, &man); err != nil {
		return nil, fmt.Errorf("pleias bundle: manifest.json: %w", err)
	}
	b := &Bundle{Dir: dir, Name: man.Name, Cfg: defaultConfig(), files: man.Models, configs: man.Configs,
		loaded: map[string]*onnx.Model{}}
	if len(man.Defaults) > 0 {
		if err := json.Unmarshal(man.Defaults, &b.Cfg); err != nil {
			return nil, fmt.Errorf("pleias bundle: manifest.json defaults: %w", err)
		}
	}
	if v, ok := man.Configs["vocabs"]; ok {
		vb, err := os.ReadFile(filepath.Join(dir, v))
		if err != nil {
			return nil, fmt.Errorf("pleias bundle: %w", err)
		}
		if err := json.Unmarshal(vb, &b.Vocabs); err != nil {
			return nil, fmt.Errorf("pleias bundle: %s: %w", v, err)
		}
	}
	return b, nil
}

// path is the file the manifest names for key, or "".
func (b *Bundle) path(key string) string {
	if f, ok := b.files[key]; ok {
		return filepath.Join(b.Dir, f)
	}
	return ""
}

// Has reports whether the manifest names key and its file is present.
func (b *Bundle) Has(key string) bool {
	p := b.path(key)
	if p == "" {
		return false
	}
	_, err := os.Stat(p)
	return err == nil
}

// rel2 loads the rel2 layout model and its glyph embedding, once.
func (b *Bundle) rel2() (*Model, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.rel != nil {
		return b.rel, nil
	}
	if b.path("rel2") == "" || b.path("rel2_gemb") == "" {
		return nil, fmt.Errorf("pleias bundle: manifest has no rel2 model")
	}
	m, err := Load(b.path("rel2"), b.path("rel2_gemb"))
	if err != nil {
		return nil, fmt.Errorf("pleias bundle: %w", err)
	}
	m.spans = b.Cfg.RelSpans
	b.rel = m
	return m, nil
}

// model loads the model the manifest names for key, once.
func (b *Bundle) model(key string) (*onnx.Model, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if m, ok := b.loaded[key]; ok {
		return m, nil
	}
	p := b.path(key)
	if p == "" {
		return nil, fmt.Errorf("pleias bundle: manifest has no %q model", key)
	}
	m, err := onnx.LoadFile(p)
	if err != nil {
		return nil, fmt.Errorf("pleias bundle: %s: %w", filepath.Base(p), err)
	}
	b.loaded[key] = m
	return m, nil
}

// config decodes the bundle file the manifest names for a config key. It
// reports false when the manifest names none.
func (b *Bundle) config(key string, v any) (bool, error) {
	f, ok := b.configs[key]
	if !ok {
		return false, nil
	}
	raw, err := os.ReadFile(filepath.Join(b.Dir, f))
	if err != nil {
		return false, fmt.Errorf("pleias bundle: %w", err)
	}
	if err := json.Unmarshal(raw, v); err != nil {
		return false, fmt.Errorf("pleias bundle: %s: %w", f, err)
	}
	return true, nil
}
