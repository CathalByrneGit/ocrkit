package ocr

import (
	"image"
	"image/color"
	"image/draw"
	"strings"
	"sync"
	"unicode"

	"golang.org/x/image/font"
	"golang.org/x/image/font/gofont/goregular"
	"golang.org/x/image/font/opentype"
	"golang.org/x/image/math/fixed"
)

// Calibration: models do not say how they want their pixels. When the
// normalisation, colour order or resize mode is "auto" and nothing (a
// config file, the PaddleOCR class layout) settles it, the recognizer reads
// a few words rendered with an embedded font under each candidate setting
// and keeps the one that reads them best.

var calibWords = []string{"Invoice", "2024", "Total", "amount"}

var (
	calibFontOnce sync.Once
	calibFont     *opentype.Font
)

// renderWord draws text in black on white at roughly height h.
func renderWord(text string, h int) *RGB {
	calibFontOnce.Do(func() { calibFont, _ = opentype.Parse(goregular.TTF) })
	if calibFont == nil {
		return nil
	}
	size := float64(h) * 0.62
	face, err := opentype.NewFace(calibFont, &opentype.FaceOptions{Size: size, DPI: 72, Hinting: font.HintingFull})
	if err != nil {
		return nil
	}
	defer face.Close()
	adv := font.MeasureString(face, text).Ceil()
	pad := h / 4
	img := image.NewRGBA(image.Rect(0, 0, adv+2*pad, h))
	draw.Draw(img, img.Bounds(), image.White, image.Point{}, draw.Src)
	m := face.Metrics()
	base := (h + m.Ascent.Ceil() - m.Descent.Ceil()) / 2
	d := &font.Drawer{Dst: img, Src: image.NewUniform(color.Black), Face: face, Dot: fixed.P(pad, base)}
	d.DrawString(text)
	return FromImage(img)
}

type calibCand struct {
	norm, color, resize string
}

// calibrate tries candidate input settings and returns the best-reading
// one, or ok=false when no candidate reads the words at all.
func (r *Recognizer) calibrate(a Adapter, cfg ModelConfig, vocab map[string]bool) (Adapter, float64, bool) {
	// words the vocabulary can spell (lower-case when it has no capitals)
	lower := !vocab["A"] && vocab["a"]
	var words []string
	var imgs []*RGB
	for _, w := range calibWords {
		if lower {
			w = strings.ToLower(w)
		}
		ok := true
		for _, c := range w {
			if !vocab[string(c)] {
				ok = false
			}
		}
		if !ok {
			continue
		}
		if img := renderWord(w, max(32, r.height)); img != nil {
			words, imgs = append(words, w), append(imgs, img)
		}
	}
	if len(words) < 2 {
		return a, 0, false
	}
	norms := []string{a.Norm}
	if auto(a.Norm) {
		norms = []string{"paddle", "imagenet", "unit"}
		if len(cfg.Mean) > 0 {
			norms = append([]string{"auto"}, norms...) // auto = the config's mean/std
		}
	}
	colors := []string{a.Color}
	if auto(a.Color) && r.feed.ch == 3 {
		colors = []string{"rgb", "bgr"}
	}
	resizes := []string{a.Resize}
	if auto(a.Resize) && r.width > 0 {
		resizes = []string{"pad", "stretch"}
	}
	best, bestScore := a, -1.0
	for _, n := range norms {
		for _, c := range colors {
			for _, rs := range resizes {
				try := a
				try.Norm, try.Color, try.Resize = n, c, rs
				f, err := newFeeder(r.model, try, cfg, "paddle", false)
				if err != nil {
					continue
				}
				saved, savedStretch := r.feed, r.stretch
				r.feed, r.stretch = f, rs == "stretch" && r.width > 0
				units := make([]unit, len(imgs))
				for i, img := range imgs {
					units[i] = unit{img: img, wfrac: 1, ratio: float64(img.W) / float64(img.H)}
				}
				res, err := r.runBatch(units, seq(len(units)))
				r.feed, r.stretch = saved, savedStretch
				if err != nil {
					continue
				}
				score := 0.0
				for i, w := range words {
					got := res[i].Text
					if lower {
						got = strings.ToLower(got)
					}
					sim := 1 - float64(editDistance(got, w))/float64(max(len([]rune(w)), len([]rune(got))))
					score += sim * (0.5 + 0.5*float64(res[i].Confidence))
				}
				score /= float64(len(words))
				if score > bestScore+1e-6 {
					best, bestScore = try, score
				}
			}
		}
	}
	return best, bestScore, bestScore >= 0.5
}

func seq(n int) []int {
	s := make([]int, n)
	for i := range s {
		s[i] = i
	}
	return s
}

func editDistance(a, b string) int {
	ra, rb := []rune(a), []rune(b)
	prev := make([]int, len(rb)+1)
	cur := make([]int, len(rb)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(ra); i++ {
		cur[0] = i
		for j := 1; j <= len(rb); j++ {
			cost := 1
			if unicode.ToLower(ra[i-1]) == unicode.ToLower(rb[j-1]) { // case is not what calibration is about
				cost = 0
			}
			cur[j] = min(prev[j]+1, cur[j-1]+1, prev[j-1]+cost)
		}
		prev, cur = cur, prev
	}
	return prev[len(rb)]
}
