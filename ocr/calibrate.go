package ocr

import (
	"image"
	"image/color"
	"image/draw"
	"math"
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

var calibWords = []string{"Invoice", "2024", "Total", "amount", "Bill", "Ltd", "$183.40", "04/11/2025", "Phone:", "Illicit"}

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

// calibrate tries candidate input settings (and class layouts, when the
// output leaves that open) and returns the best-reading one, or ok=false
// when no candidate reads the words at all. It leaves r.classes set to the
// best layout.
func (r *Recognizer) calibrate(a Adapter, cfg ModelConfig, vocab map[string]bool, layouts [][]string, prefer string) (Adapter, float64, bool) {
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
		// sharp, and small (upscaled by the recognizer, as real crops often
		// are): clean renders alone rarely tell candidates apart
		for _, h := range []int{max(32, r.height), 18} {
			if img := renderWord(w, h); img != nil {
				words, imgs = append(words, w), append(imgs, img)
			}
		}
	}
	if len(words) < 2 {
		return a, 0, false
	}
	norms := []string{a.Norm}
	if auto(a.Norm) {
		norms = []string{"paddle", "imagenet", "unit", "invert"}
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
	bestLayout := r.classes
	pref, prefScore, prefLayout := a, -1.0, r.classes
	for _, layout := range layouts {
		r.classes = layout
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
						best, bestScore, bestLayout = try, score, layout
					}
					if n == prefer && score > prefScore {
						pref, prefScore, prefLayout = try, score, layout
					}
				}
			}
		}
	}
	if prefScore >= 0.5 && prefScore >= bestScore-0.03 {
		best, bestScore, bestLayout = pref, prefScore, prefLayout
	}
	r.classes = bestLayout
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

var testLines = []string{"Invoice 2024 Total", "Amount due 1,250.00", "Bill to: Acme Ltd"}

// testPage renders a few lines of text on a white page for detector
// calibration and returns the page with each line's box.
func testPage() (*RGB, []Rect) {
	const W, lh, gap, margin = 640, 30, 26, 40
	H := margin*2 + len(testLines)*lh + (len(testLines)-1)*gap
	page := &RGB{W: W, H: H, Pix: make([]uint8, W*H*3)}
	for i := range page.Pix {
		page.Pix[i] = 255
	}
	var boxes []Rect
	for i, t := range testLines {
		img := renderWord(t, lh)
		if img == nil {
			return nil, nil
		}
		y0 := margin + i*(lh+gap)
		x0 := margin
		ink := Rect{X0: math.Inf(1), Y0: math.Inf(1), X1: -1, Y1: -1}
		for y := 0; y < img.H && y0+y < H; y++ {
			for x := 0; x < img.W && x0+x < W; x++ {
				p := (y*img.W + x) * 3
				q := ((y0+y)*W + x0 + x) * 3
				copy(page.Pix[q:q+3], img.Pix[p:p+3])
				if img.Pix[p] < 128 {
					fx, fy := float64(x0+x), float64(y0+y)
					ink = Rect{X0: math.Min(ink.X0, fx), Y0: math.Min(ink.Y0, fy), X1: math.Max(ink.X1, fx+1), Y1: math.Max(ink.Y1, fy+1)}
				}
			}
		}
		boxes = append(boxes, ink)
	}
	return page, boxes
}
