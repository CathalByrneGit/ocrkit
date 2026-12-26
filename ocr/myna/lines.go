package myna

import (
	"image"
	"math"
	"slices"
	"strings"
	"unicode"

	"github.com/CathalByrneGit/ocrkit/internal/cv"
)

// The line stage: detect, split across columns, fit, read, and drop what was
// read with too little confidence.
const (
	minConf  = 0.3
	tallMul  = 1.3
	flipGain = 0.05
)

type word struct {
	box  [4]float32
	text string
}

// segment is a read line.
type segment struct {
	text  string
	box   [4]float32
	size  float64
	conf  float64
	words []word
	// spaced holds a line's words as written apart, when words splits Han
	// and kana into characters.
	spaced []word
	line   int    // the printed line the segment is part of
	src    string // the group that read it: L, C, W or H
	hand   bool
	alt    string // L's reading of a line the handwriting reader took over
	altW   []word
}

type lineReader struct {
	det *detector
	fit *refiner
	rec *routed
}

func openLines(dir string) (*lineReader, error) {
	det, err := openDetector(dir)
	if err != nil {
		return nil, err
	}
	fit, err := openRefiner(dir)
	if err != nil {
		return nil, err
	}
	rec, err := openRouted(dir)
	if err != nil {
		return nil, err
	}
	return &lineReader{det, fit, rec}, nil
}

type geometry struct{ x0, sx float64 }

// cropStrips makes a line's crops. flip reads it as light type.
func cropStrips(g *image.Gray, l seen, flip bool) (strips, geometry) {
	ink := inkPlane(straighten(g, l.centre, l.h), flip)
	crop := resizeCrop(ink, cropHeight)
	s := strips{crop: crop,
		hi:   func() cv.Plane { return resizeCrop(ink, hiHeight) },
		tall: func() cv.Plane { return resizeCrop(inkPlane(straighten(g, l.centre, l.h*tallMul), flip), hiHeight) },
	}
	return s, geometry{
		x0: math.Floor(float64(l.centre[0][0]) - max(l.h, 2)*padX),
		sx: float64(ink.W) / float64(max(crop.W, 1)),
	}
}

// textured reports a strip that may be light type on a textured ground: a
// light tail, but dark pixels too.
func textured(st cv.Image) bool {
	n := len(st.Pix)
	if n < 64 {
		return false
	}
	var hist [256]int
	for _, v := range st.Pix {
		hist[v]++
	}
	cum := cumulate(&hist)
	med := above(&cum, n/2-1)
	if med < darkMedian {
		return false
	}
	dark, light := 0, 0
	for i, v := range hist {
		if i < med-40 {
			dark += v
		}
		if i >= med+41 {
			light += v
		}
	}
	return float64(light)/float64(n) >= lightTail && float64(dark)/float64(n) >= 0.005
}

// isIdeograph is a Han or kana character, written without spaces.
func isIdeograph(r rune) bool {
	return r >= 0x3040 && r <= 0x30ff || r >= 0x3400 && r <= 0x9fff || r >= 0xf900 && r <= 0xfaff || r >= 0x20000 && r <= 0x2fa1f
}

// wordBoxes places a line's words from its characters' positions. apart
// makes each Han or kana character a word of its own.
func wordBoxes(text string, xs []float64, geo geometry, box [4]float32, apart bool) []word {
	rs := []rune(text)
	if len(xs) != len(rs) || len(rs) == 0 {
		return []word{{box, text}}
	}
	px := make([]float64, len(xs))
	for i, u := range xs {
		px[i] = geo.x0 + u*geo.sx
	}
	pitch := float64(box[3]-box[1]) * 0.5
	if len(px) > 1 {
		d := make([]float64, len(px)-1)
		for i := range d {
			d[i] = math.Abs(px[i+1] - px[i])
		}
		pitch = median(d)
	}
	pitch = max(pitch, 1)
	var out []word
	var cur []rune
	lo, hi := 0.0, 0.0
	flush := func() {
		if len(cur) > 0 {
			out = append(out, word{[4]float32{float32(lo - pitch/2), box[1], float32(hi + pitch/2), box[3]}, string(cur)})
			cur = cur[:0]
		}
	}
	add := func(r rune, x float64) {
		if len(cur) == 0 {
			lo, hi = x, x
		}
		lo, hi = min(lo, x), max(hi, x)
		cur = append(cur, r)
	}
	for i, r := range rs {
		switch {
		case r == ' ':
			flush()
		case apart && isIdeograph(r):
			flush()
			add(r, px[i])
			flush()
		default:
			add(r, px[i])
		}
	}
	flush()
	return out
}

// lines reads a page.
func (e *lineReader) lines(g *image.Gray) ([]segment, error) {
	found, err := e.det.detect(g)
	if err != nil {
		return nil, err
	}
	found = splitChannels(g, splitAligned(g, splitGutters(g, found)), channelMinLines)
	if len(found) == 0 {
		return nil, nil
	}
	raw := make([]seen, len(found))
	for i, l := range found {
		raw[i] = seen{l.Centre, l.H}
	}
	fitted, err := e.fit.refine(g, raw)
	if err != nil {
		return nil, err
	}
	crops := make([]strips, len(fitted))
	geos := make([]geometry, len(fitted))
	for i, l := range fitted {
		crops[i], geos[i] = cropStrips(g, l, false)
	}
	c, err := e.rec.read(crops)
	if err != nil {
		return nil, err
	}
	// Lines that may be light type on a textured ground are read flipped too.
	var again []int
	for i, l := range fitted {
		if textured(straighten(g, l.centre, l.h)) {
			again = append(again, i)
		}
	}
	if len(again) > 0 {
		sub := make([]strips, len(again))
		subGeo := make([]geometry, len(again))
		for i, k := range again {
			sub[i], subGeo[i] = cropStrips(g, fitted[k], true)
		}
		f, err := e.rec.read(sub)
		if err != nil {
			return nil, err
		}
		for i, k := range again {
			was := c.out[k].conf
			if strings.TrimSpace(c.out[k].text) == "" {
				was = -1
			}
			if strings.TrimSpace(f.out[i].text) == "" || f.out[i].conf <= was+flipGain {
				continue
			}
			c.out[k], c.src[k], geos[k] = f.out[i], f.src[i], subGeo[i]
			c.alt[k], c.altXS[k] = f.alt[i], f.altXS[i]
		}
	}
	var out []segment
	for k, l := range found {
		r := c.out[k]
		text := strings.TrimFunc(r.text, unicode.IsSpace)
		if text == "" || r.conf < minConf {
			continue
		}
		s := segment{text: text, box: l.Box, size: l.H, conf: r.conf, src: c.src[k], hand: c.src[k] == "H",
			words: wordBoxes(text, r.xs, geos[k], l.Box, true)}
		s.line = k
		if strings.ContainsFunc(text, isIdeograph) {
			s.spaced = wordBoxes(text, r.xs, geos[k], l.Box, false)
		}
		if alt := strings.TrimSpace(c.alt[k]); alt != "" {
			s.alt, s.altW = alt, wordBoxes(alt, c.altXS[k], geos[k], l.Box, true)
		}
		out = append(out, s)
	}
	return slices.Clip(out), nil
}
