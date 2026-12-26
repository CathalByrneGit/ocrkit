package ocria

import (
	"encoding/json"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"time"
	"unicode/utf8"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Engine reads page images with the models of one directory. It is safe for
// concurrent use.
type Engine struct {
	det    detector
	router router
	recs   [4]*recognizer
}

// Open loads det.onnx, router.onnx and the four rec_<group>.onnx with their
// character sets from dir.
func Open(dir string) (*Engine, error) {
	load := func(name string) (*onnx.Model, error) {
		m, err := onnx.LoadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, fmt.Errorf("%s: %w", name, err)
		}
		return m, nil
	}
	e := &Engine{det: detector{thresh: 0.5, merge: 0.6}}
	var err error
	if e.det.m, err = load("det.onnx"); err != nil {
		return nil, err
	}
	// thresholds the detector was tuned with ship next to it
	var meta struct{ Thresh, Merge *float32 }
	if b, err := os.ReadFile(filepath.Join(dir, "det.meta.json")); err == nil && json.Unmarshal(b, &meta) == nil {
		if meta.Thresh != nil {
			e.det.thresh = *meta.Thresh
		}
		if meta.Merge != nil {
			e.det.merge = *meta.Merge
		}
	}
	if e.router.m, err = load("router.onnx"); err != nil {
		return nil, err
	}
	for i, g := range groups {
		r := &recognizer{inputH: recH, xscale: 1}
		if r.m, err = load("rec_" + g + ".onnx"); err != nil {
			return nil, err
		}
		b, err := os.ReadFile(filepath.Join(dir, "rec_"+g+".charset.json"))
		if err != nil {
			return nil, err
		}
		if err := json.Unmarshal(b, &r.chars); err != nil {
			return nil, fmt.Errorf("rec_%s.charset.json: %w", g, err)
		}
		meta := struct {
			VisualRTL bool    `json:"visual_rtl"`
			InputH    int     `json:"input_h"`
			XScale    float64 `json:"xscale"`
		}{InputH: recH, XScale: 1}
		if b, err := os.ReadFile(filepath.Join(dir, "rec_"+g+".meta.json")); err == nil {
			if err := json.Unmarshal(b, &meta); err != nil {
				return nil, fmt.Errorf("rec_%s.meta.json: %w", g, err)
			}
		}
		r.visualRTL, r.inputH, r.xscale = meta.VisualRTL, meta.InputH, meta.XScale
		if err := r.init(); err != nil {
			return nil, fmt.Errorf("rec_%s: %w", g, err)
		}
		e.recs[i] = r
	}
	return e, nil
}

// Read reads one page image.
func (e *Engine) Read(src image.Image) (*ocr.Result, error) {
	start := time.Now()
	m := rgbImage(src)
	lines, err := e.page(m)
	if err != nil {
		return nil, err
	}
	res := &ocr.Result{Width: m.w, Height: m.h, Lines: lines}
	res.Timing.Total = time.Since(start)
	return res, nil
}

// readConf is the confidence of a set of readings, weighted by length.
func readConf(reads []read) float32 {
	var num, den float32
	for _, r := range reads {
		n := float32(max(utf8.RuneCountInString(strings.TrimSpace(r.text)), 1))
		num += float32(r.conf * n)
		den += n
	}
	if den > 0 {
		return num / den
	}
	return 0
}

const (
	faintConf = float32(0.9)

	retryMaxConf      = float32(0.56)
	retryMinBoxes     = 4
	retryMaxLongShare = float32(0.45)
	retryMargin       = float32(0.15)
	sparseMaxLong     = 5
)

// page is LiteParse's run_image_in for a whole page.
func (e *Engine) page(img0 *img) ([]ocr.Line, error) {
	boxes, faint, err := e.det.detectFaint(img0)
	if err != nil {
		return nil, err
	}
	sideways := false
	var flipHint *bool
	var turned *img
	tall := mostlyTall(boxes)
	if looksSideways(boxes) || tall {
		t := img0.rot90(1)
		tboxes, err := e.det.detect(t)
		if err != nil {
			return nil, err
		}
		longer := longLines(tboxes) > 2*longLines(boxes)+5
		margin := float32(0.1)
		if longer {
			margin = 0.05
		}
		if longer || tall {
			confT, flipT, err := e.sampleConf(t, tboxes)
			if err != nil {
				return nil, err
			}
			conf, _, err := e.sampleConf(img0, boxes)
			if err != nil {
				return nil, err
			}
			if confT > conf+margin {
				turned, boxes, faint, sideways, flipHint = t, tboxes, nil, true, &flipT
			}
		}
	}
	m := img0
	if turned != nil {
		m = turned
	}
	boxes = splitGutters(m, boxes)
	page := pageReads{orient: [4]float64{1, 0, 0, 0}}
	if len(boxes) > 0 {
		if page, err = e.readBoxes(m, boxes, flipHint); err != nil {
			return nil, err
		}
	}
	routerSideways := page.orient[1]+page.orient[3] > 0.55
	lowConf := len(boxes) >= retryMinBoxes && readConf(page.reads) < retryMaxConf &&
		float32(longLines(boxes)) <= float32(retryMaxLongShare*float32(len(boxes)))
	sparse := longLines(boxes) <= sparseMaxLong
	if !sideways && (routerSideways || lowConf || sparse) {
		t := img0.rot90(1)
		try := routerSideways || lowConf
		if !try {
			coarse, _, _, err := e.det.at(t, detLongSide)
			if err != nil {
				return nil, err
			}
			try = longLines(coarse) > 2*longLines(boxes)+5
		}
		if try {
			tboxes, err := e.det.detect(t)
			if err != nil {
				return nil, err
			}
			confT, flipT, err := e.sampleConf(t, tboxes)
			if err != nil {
				return nil, err
			}
			margin := retryMargin
			if routerSideways {
				margin = 0.08
			}
			if confT > readConf(page.reads)+margin {
				turned, m = t, t
				boxes, faint, sideways = splitGutters(t, tboxes), nil, true
				if page, err = e.readBoxes(t, boxes, &flipT); err != nil {
					return nil, err
				}
			}
		}
	}
	reads, flip, dom := page.reads, page.flip, page.dom
	// read small junk detections again, in their row's height
	if !flip && !sideways {
		var at []int
		var crops []*img
		for k, q := range boxes {
			if !isJunk(reads[k].text, reads[k].conf) {
				continue
			}
			if r, ok := rowBox(q, boxes, m); ok {
				at = append(at, k)
				crops = append(crops, cropQuad(m, r))
			}
		}
		if len(at) > 0 {
			res, err := e.recs[dom].read(crops)
			if err != nil {
				return nil, err
			}
			for i, k := range at {
				text, conf := cleanLatin(res[i].text), res[i].conf
				if conf > reads[k].conf &&
					(!isJunk(text, conf) && isShortToken(text) || isTableSymbol(text, conf)) &&
					!inGutter(boxes[k], boxes) {
					reads[k] = read{text: text, conf: conf}
				}
			}
		}
	}
	lineCount := len(boxes)
	symbol := make([]bool, len(boxes))
	for k, q := range boxes {
		if !flip && !sideways && isTableSymbol(reads[k].text, reads[k].conf) {
			_, inRow := rowBox(q, boxes, m)
			symbol[k] = inRow && !inGutter(q, boxes)
		}
	}
	if len(faint) > 0 && !flip {
		crops := make([]*img, len(faint))
		for i, b := range faint {
			crops[i] = cropQuad(m, b)
		}
		res, err := e.recs[dom].read(crops)
		if err != nil {
			return nil, err
		}
		for i, q := range faint {
			text, conf := cleanLatin(res[i].text), res[i].conf
			sym := isTableSymbol(text, conf)
			if (conf >= faintConf && isShortToken(text) || sym) && !inGutter(q, boxes[:lineCount]) {
				boxes = append(boxes, q)
				reads = append(reads, read{text: text, conf: conf})
				symbol = append(symbol, sym)
			}
		}
	}
	var out []ocr.Line
	for k, q := range boxes {
		text, conf := reads[k].text, reads[k].conf
		if strings.TrimSpace(text) == "" || isJunk(text, conf) && !symbol[k] {
			continue
		}
		pts := readingFrame(q, flip, sideways, img0.w)
		x0, y0, x1, y1 := bounds(pts)
		line := ocr.Line{
			Text: text, Confidence: conf, DetScore: 1,
			BBox: ocr.Rect{X0: trunc(x0), Y0: trunc(y0), X1: trunc(x1), Y1: trunc(y1)},
		}
		for i, p := range pts {
			line.Box[i] = ocr.Point{X: float64(p[0]), Y: float64(p[1])}
		}
		upright := !flip && !sideways && pts[1][0] > pts[0][0] && abs32(pts[1][1]-pts[0][1]) < float32(0.2*(pts[1][0]-pts[0][0]))
		if upright {
			line.Words = wordBoxes(text, reads[k].words, pts)
		}
		out = append(out, line)
	}
	return out, nil
}

func trunc(v float32) float64 { return math.Trunc(float64(v)) }

// sampleConf reads a page's widest lines, to compare ways up.
func (e *Engine) sampleConf(m *img, boxes []quad) (float32, bool, error) {
	width := func(q quad) float32 {
		x0, _, x1, _ := bounds(q)
		return x1 - x0
	}
	sample := slices.Clone(boxes)
	sort.SliceStable(sample, func(i, j int) bool { return width(sample[i]) > width(sample[j]) })
	sample = sample[:min(len(sample), 24)]
	if len(sample) == 0 {
		return 0, false, nil
	}
	page, err := e.readBoxes(m, sample, nil)
	if err != nil {
		return 0, false, err
	}
	return readConf(page.reads), page.flip, nil
}

type pageReads struct {
	reads  []read
	flip   bool
	dom    int // the page's main recogniser group
	orient [4]float64
}

func mean(reads []read, idx []int) float64 {
	s := 0.0
	for _, i := range idx {
		s += float64(reads[i].conf)
	}
	return s / float64(len(idx))
}

// readBoxes routes and reads lines, rescuing a page wrongly taken for Latin.
func (e *Engine) readBoxes(m *img, boxes []quad, flipHint *bool) (pageReads, error) {
	var page pageReads
	crops := make([]*img, len(boxes))
	for i, b := range boxes {
		crops[i] = cropQuad(m, b)
	}
	r, err := e.router.route(crops)
	if err != nil {
		return page, err
	}
	gs := r.groups
	page.flip, page.orient = r.flip, r.orient
	if flipHint != nil {
		page.flip = *flipHint
	}
	if page.flip {
		for i, c := range crops {
			crops[i] = c.rot90(2)
		}
	}
	n := len(crops)
	out := make([]read, n)
	// readIdx reads the lines idx with one group's recogniser.
	readIdx := func(g int, idx []int) ([]read, error) {
		sub := make([]*img, len(idx))
		for i, k := range idx {
			sub[i] = crops[k]
		}
		return e.recs[g].read(sub)
	}
	of := func(g int, is bool) (idx []int) {
		for i := range n {
			if (gs[i] == g) == is {
				idx = append(idx, i)
			}
		}
		return
	}
	for g := range groups {
		idx := of(g, true)
		if len(idx) == 0 {
			continue
		}
		res, err := readIdx(g, idx)
		if err != nil {
			return page, err
		}
		for i, k := range idx {
			out[k] = res[i]
		}
	}
	dom := majority(gs)
	const keepConf = float32(0.75)
	if dom == 0 {
		const rescueConf, rescueMargin, rescueShare = 0.75, 0.15, 0.2
		if lat := of(dom, true); len(lat) > 0 && max(r.share[1], r.share[2], r.share[3]) >= rescueShare {
			if latConf := mean(out, lat); latConf < rescueConf {
				sample := lat[:min(len(lat), 40)]
				best, bestConf := -1, latConf+rescueMargin
				for g := 1; g < 4; g++ {
					if r.share[g] < rescueShare {
						continue
					}
					res, err := readIdx(g, sample)
					if err != nil {
						return page, err
					}
					all := make([]int, len(res))
					for i := range all {
						all[i] = i
					}
					if c := mean(res, all); c >= bestConf {
						best, bestConf = g, c
					}
				}
				if best >= 0 {
					res, err := readIdx(best, lat)
					if err != nil {
						return page, err
					}
					for i, k := range lat {
						if !(out[k].conf >= keepConf && out[k].conf >= res[i].conf) {
							out[k], gs[k] = res[i], best
						}
					}
					dom = best
				}
			}
		}
		if dom == 0 {
			const lineMargin, lineShare, lineConf = float32(0.1), 0.15, float32(0.8)
			for g := 1; g < 4; g++ {
				if r.share[g] < lineShare {
					continue
				}
				weak := of(0, true)
				if len(weak) == 0 {
					break
				}
				res, err := readIdx(g, weak)
				if err != nil {
					return page, err
				}
				for i, k := range weak {
					own := scriptChars(g, res[i].text)
					if res[i].conf >= out[k].conf+lineMargin && res[i].conf >= lineConf && own >= 3 && own > latinLetters(res[i].text) {
						out[k], gs[k] = res[i], g
					}
				}
			}
		}
	}
	if odd := of(dom, false); len(odd) > 0 {
		res, err := readIdx(dom, odd)
		if err != nil {
			return page, err
		}
		for i, k := range odd {
			own := scriptChars(gs[k], out[k].text)
			routedOK := out[k].conf >= keepConf && own >= 2 && own > latinLetters(out[k].text)
			if !routedOK && (out[k].conf < res[i].conf+0.1 || own < 3) {
				out[k] = res[i]
			}
		}
	}
	for i := range out {
		out[i].text = cleanLatin(out[i].text)
	}
	page.reads, page.dom = out, dom
	return page, nil
}

// wordBoxes places each word along its line, when the recogniser's spans
// match the words.
func wordBoxes(text string, spans [][2]float32, p quad) []ocr.Word {
	words := strings.Fields(text)
	if len(words) < 2 || len(words) != len(spans) {
		return nil
	}
	at := func(a, b [2]float32, f float32) [2]float32 {
		return [2]float32{a[0] + float32((b[0]-a[0])*f), a[1] + float32((b[1]-a[1])*f)}
	}
	var out []ocr.Word
	for i, w := range words {
		f0, f1 := spans[i][0], spans[i][1]
		x0, y0, x1, y1 := bounds(quad{at(p[0], p[1], f0), at(p[0], p[1], f1), at(p[3], p[2], f1), at(p[3], p[2], f0)})
		out = append(out, ocr.Word{Text: w, BBox: ocr.Rect{X0: float64(x0), Y0: float64(y0), X1: float64(x1), Y1: float64(y1)}})
	}
	return out
}
