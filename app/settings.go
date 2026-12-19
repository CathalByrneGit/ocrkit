package app

import (
	"github.com/ocrkit/ocrkit/doc"
	"github.com/ocrkit/ocrkit/ocr"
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
		DropScore: float32(s.MinConfidence),
	}
}
