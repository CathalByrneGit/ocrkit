package app

import (
	"slices"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Settings are the per-run knobs shown under "Advanced settings".
// Zero values mean the default.
type Settings struct {
	// MaxSide is the longest image side given to the detector. Raise it
	// (1280-2048) for small text on large pages; lower is faster.
	MaxSide int `json:"max_side"`
	// Thresh binarises the detector's text-probability map.
	Thresh float64 `json:"thresh"`
	// BoxThresh drops detected boxes whose mean probability is lower.
	BoxThresh float64 `json:"box_thresh"`
	// UnclipRatio grows each box before it is cropped for recognition.
	UnclipRatio float64 `json:"unclip_ratio"`
	// MinConfidence drops lines whose recognition confidence is lower.
	MinConfidence float64 `json:"min_confidence"`
	// DPI renders PDF pages at this resolution.
	DPI int `json:"dpi"`
	// ReviewBelow flags extracted fields with a lower confidence.
	ReviewBelow float64 `json:"review_below"`

	// Model input: how pixels are fed to the recogniser. Empty or "auto"
	// lets ocrkit work it out (model shapes, config, a calibration read).
	RecNorm   string `json:"rec_norm,omitempty"`   // auto, paddle, imagenet, unit, raw
	RecColor  string `json:"rec_color,omitempty"`  // auto, rgb, bgr, gray
	RecResize string `json:"rec_resize,omitempty"` // auto, pad, stretch
	Words     string `json:"words,omitempty"`      // auto, on, off: read word by word
	Blank     string `json:"blank,omitempty"`      // auto, first, last: CTC blank class
	DetNorm   string `json:"det_norm,omitempty"`   // auto, paddle, imagenet, unit, raw
	DetColor  string `json:"det_color,omitempty"`  // auto, rgb, bgr

	// Layout picks how tables are found: "" for the built-in layout, or
	// "pleias" for Pleias-OCR's table structure model.
	Layout string `json:"layout,omitempty"`
}

// LayoutChoices lists the allowed values of Layout ("builtin" means "").
var LayoutChoices = []string{"builtin", "pleias"}

// AdapterChoices lists the allowed values of the model-input settings.
var AdapterChoices = map[string][]string{
	"rec_norm":   ocr.Norms,
	"rec_color":  {"auto", "rgb", "bgr", "gray"},
	"rec_resize": {"auto", "pad", "stretch"},
	"words":      {"auto", "on", "off"},
	"blank":      {"auto", "first", "last"},
	"det_norm":   ocr.Norms,
	"det_color":  {"auto", "rgb", "bgr"},
}

// DefaultSettings returns the values used when a field is zero.
func DefaultSettings() Settings {
	return Settings{MaxSide: 960, Thresh: 0.3, BoxThresh: 0.6, UnclipRatio: 1.8, MinConfidence: 0.5, DPI: doc.PDFDPI, ReviewBelow: 0.8}
}

// Presets mirror the fast/accurate parsing modes of hosted parsers.
var Presets = map[string]Settings{
	"fast":     {MaxSide: 736, DPI: 150},
	"balanced": {},
	"accurate": {MaxSide: 1600, BoxThresh: 0.5, UnclipRatio: 2.0, MinConfidence: 0.4, DPI: 300},
}

func (s *Settings) withDefaults() Settings {
	d := DefaultSettings()
	if s == nil {
		return d
	}
	out := *s
	if out.MaxSide <= 0 {
		out.MaxSide = d.MaxSide
	}
	if out.Thresh <= 0 {
		out.Thresh = d.Thresh
	}
	if out.BoxThresh <= 0 {
		out.BoxThresh = d.BoxThresh
	}
	if out.UnclipRatio <= 0 {
		out.UnclipRatio = d.UnclipRatio
	}
	if out.MinConfidence <= 0 {
		out.MinConfidence = d.MinConfidence
	}
	if out.DPI <= 0 {
		out.DPI = d.DPI
	}
	if out.ReviewBelow <= 0 {
		out.ReviewBelow = d.ReviewBelow
	}
	for k, v := range map[string]*string{"rec_norm": &out.RecNorm, "rec_color": &out.RecColor, "rec_resize": &out.RecResize, "words": &out.Words, "blank": &out.Blank, "det_norm": &out.DetNorm, "det_color": &out.DetColor} {
		if !slices.Contains(AdapterChoices[k], *v) || *v == "auto" {
			*v = ""
		}
	}
	if out.Layout != "pleias" {
		out.Layout = ""
	}
	out.MaxSide = min(max(out.MaxSide, 320), 4096)
	out.DPI = min(max(out.DPI, 72), 600)
	return out
}

// ResolvedPresets returns every preset with defaults filled in.
func ResolvedPresets() map[string]Settings {
	out := map[string]Settings{}
	for k, v := range Presets {
		out[k] = v.withDefaults()
	}
	return out
}

// Resolved returns the settings with defaults filled in.
func (s *Settings) Resolved() Settings { return s.withDefaults() }

func (s Settings) ocrOptions() ocr.Options {
	return ocr.Options{
		Det: ocr.DetOptions{
			MaxSide: s.MaxSide, Thresh: float32(s.Thresh), BoxThresh: float32(s.BoxThresh), UnclipRatio: s.UnclipRatio,
		},
		DropScore:  float32(s.MinConfidence),
		RecAdapter: ocr.Adapter{Norm: s.RecNorm, Color: s.RecColor, Resize: s.RecResize, Words: s.Words, Blank: s.Blank},
		DetAdapter: ocr.Adapter{Norm: s.DetNorm, Color: s.DetColor},
	}
}
