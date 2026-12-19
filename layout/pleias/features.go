// Package pleias rebuilds a page's tables with the rel2 model of
// Pleias-OCR (PleIAs/Pleias-OCR on Hugging Face, MIT licence).
//
// The features, decoding and grid builder are ported from Pleias's
// pleias_ocr/layout.py, pleias_ocr/rec.py and pleias_ocr/_vendor/tablefmt.py.
// They must match the Python closely, or rel2's predictions drift; the tests
// compare them with fixtures made by testdata/reference.py.
package pleias

import (
	"hash/crc32"
	"image"
	"image/color"
	"math"
	"regexp"
	"sort"
	"strings"
	"unicode"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

const (
	// MaxLines is the most lines rel2 is given per page.
	MaxLines = 2048
	nBuckets = 4096
	maxBag   = 64
	nFeat    = 34
)

// Classes are rel2's line classes, in output order.
var Classes = []string{
	"paragraph", "header", "heading", "title", "footer", "page_number", "field_label", "field_value",
	"table_cell", "table_header", "handwritten_note", "label", "other", "checkbox_label", "checkbox_box",
	"field_pair", "marginalia", "footnote", "caption", "catch_word", "signature_mark", "drop_capital",
	"advert", "noise", "equation",
}

const (
	clsTableCell   = 8
	clsTableHeader = 9
	clsNoise       = 23
)

// pline is one OCR line in rel2's order.
type pline struct {
	BBox ocr.Rect
	Text string
	Src  int // index in the page's lines
}

// Gray converts an image to 8-bit grayscale as OpenCV's BGR2GRAY does, on
// each pixel's non-premultiplied 8-bit colour. Common image types are read
// straight from their pixel buffers.
func Gray(img image.Image) *image.Gray {
	b := img.Bounds()
	w, h := b.Dx(), b.Dy()
	if g, ok := img.(*image.Gray); ok && b.Min == (image.Point{}) {
		return g
	}
	g := image.NewGray(image.Rect(0, 0, w, h))
	lum := func(r, gr, bl uint32) uint8 { return uint8((int(r)*4899 + int(gr)*9617 + int(bl)*1868 + 8192) >> 14) }
	switch m := img.(type) {
	case *image.Gray:
		for y := 0; y < h; y++ {
			copy(g.Pix[y*g.Stride:y*g.Stride+w], m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):])
		}
	case *image.NRGBA:
		for y := 0; y < h; y++ {
			row := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):]
			out := g.Pix[y*g.Stride:]
			for x := 0; x < w; x++ {
				p := row[x*4 : x*4+3]
				out[x] = lum(uint32(p[0]), uint32(p[1]), uint32(p[2]))
			}
		}
	case *image.RGBA:
		for y := 0; y < h; y++ {
			row := m.Pix[m.PixOffset(b.Min.X, b.Min.Y+y):]
			out := g.Pix[y*g.Stride:]
			for x := 0; x < w; x++ {
				p := row[x*4 : x*4+4]
				if p[3] == 255 {
					out[x] = lum(uint32(p[0]), uint32(p[1]), uint32(p[2]))
					continue
				}
				c := color.NRGBAModel.Convert(color.RGBA{p[0], p[1], p[2], p[3]}).(color.NRGBA)
				out[x] = lum(uint32(c.R), uint32(c.G), uint32(c.B))
			}
		}
	case *image.YCbCr: // opaque: RGBA() is already non-premultiplied
		for y := 0; y < h; y++ {
			out := g.Pix[y*g.Stride:]
			for x := 0; x < w; x++ {
				r, gr, bl, _ := m.YCbCrAt(b.Min.X+x, b.Min.Y+y).RGBA()
				out[x] = lum(r>>8, gr>>8, bl>>8)
			}
		}
	default:
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
				g.Pix[y*g.Stride+x] = lum(uint32(c.R), uint32(c.G), uint32(c.B))
			}
		}
	}
	return g
}

// prepare sorts lines as Pleias does, by (round(centre y / 8), x0), and
// keeps at most MaxLines.
func prepare(lines []ocr.Line) []pline {
	ls := make([]pline, len(lines))
	for i, l := range lines {
		ls[i] = pline{BBox: l.BBox, Text: l.Text, Src: i}
	}
	key := func(l pline) float64 { return math.RoundToEven((l.BBox.Y0 + l.BBox.Y1) / 2 / 8) }
	sort.SliceStable(ls, func(a, b int) bool {
		ka, kb := key(ls[a]), key(ls[b])
		if ka != kb {
			return ka < kb
		}
		return ls[a].BBox.X0 < ls[b].BBox.X0
	})
	if len(ls) > MaxLines {
		ls = ls[:MaxLines]
	}
	return ls
}

var bullet = regexp.MustCompile(`^[-•·*–—▪◦●□☐]`)

func b2f(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// baseFeats is layout.py's base_feats: 18 geometry and text features per
// line, and the character-trigram buckets for the glyph embedding.
func baseFeats(ls []pline, W, H int) (f [][]float32, bags [][]int) {
	hs := make([]float64, len(ls))
	for i, l := range ls {
		hs[i] = l.BBox.Y1 - l.BBox.Y0
	}
	mh := 1.0
	if len(hs) > 0 {
		mh = medianF(hs)
	}
	if mh == 0 {
		mh = 1
	}
	fw, fh := float64(W), float64(H)
	for _, l := range ls {
		x0, y0, x1, y1 := l.BBox.X0, l.BBox.Y0, l.BBox.X1, l.BBox.Y1
		t := strings.TrimSpace(strings.ReplaceAll(l.Text, "\x1f", " "))
		rs := []rune(t)
		n := float64(max(1, len(rs)))
		var digits, uppers float64
		for _, r := range rs {
			digits += b2f(unicode.IsDigit(r))
			uppers += b2f(unicode.IsUpper(r))
		}
		last := ""
		if len(rs) > 0 {
			last = string(rs[len(rs)-1])
		}
		row := []float64{
			x0 / fw, y0 / fh, x1 / fw, y1 / fh, (x0 + x1) / 2 / fw, (y0 + y1) / 2 / fh,
			math.Log(math.Max(1, y1-y0) / mh), math.Log(math.Max(1, x1-x0)/math.Max(1, y1-y0)) / 4,
			(x1 - x0) / fw, (y1 - y0) / fh * 10, math.Log(n) / 5,
			digits / n, b2f(bullet.MatchString(t)),
			b2f(strings.HasSuffix(t, "-")), b2f(strings.Contains(".!?", last)), // "" counts, as in Python
			b2f(len(rs) > 0 && unicode.IsUpper(rs[0])),
			b2f(strings.HasSuffix(t, ":")), uppers / n,
		}
		out := make([]float32, len(row))
		for i, v := range row {
			out[i] = float32(v)
		}
		f = append(f, out)
		bags = append(bags, trigrams(t))
	}
	return f, bags
}

func trigrams(t string) []int {
	s := []rune("^" + strings.ToLower(t) + "$")
	n := max(1, len(s)-2)
	var bag []int
	for i := 0; i < n && len(bag) < maxBag; i++ {
		seg := string(s[i:min(i+3, len(s))])
		bag = append(bag, int(crc32.ChecksumIEEE([]byte(seg))%nBuckets))
	}
	return bag
}

// glyphEmb averages the embedding rows of each line's trigram buckets.
func glyphEmb(gemb []float32, dim int, bags [][]int) [][]float32 {
	out := make([][]float32, len(bags))
	for i, bag := range bags {
		out[i] = make([]float32, dim)
		if len(bag) == 0 {
			continue
		}
		acc := make([]float64, dim)
		for _, b := range bag {
			row := gemb[b*dim : (b+1)*dim]
			for k, v := range row {
				acc[k] += float64(v)
			}
		}
		for k := range acc {
			out[i][k] = float32(acc[k] / float64(len(bag)))
		}
	}
	return out
}

// features builds rel2's 34 features per line: base, rule and visual.
func features(g *image.Gray, ls []pline) (f [][]float32, bags [][]int) {
	hr, vr, w, h := ruleMaps(g)
	return featuresWith(g, ls, hr, vr, w, h)
}

// featuresWith is features with the page's rule maps already made.
func featuresWith(g *image.Gray, ls []pline, hr, vr []uint8, w, h int) (f [][]float32, bags [][]int) {
	b := g.Bounds()
	base, bags := baseFeats(ls, b.Dx(), b.Dy())
	rule := ruleFeats(ls, hr, vr, w, h)
	vis := visFeats(g, ls)
	f = make([][]float32, len(ls))
	for i := range ls {
		row := make([]float32, 0, nFeat)
		row = append(row, base[i]...)
		row = append(row, rule[i]...)
		row = append(row, vis[i]...)
		for k, v := range row {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				row[k] = 0
			}
		}
		f[i] = row
	}
	return f, bags
}

func medianF(v []float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	n := len(s)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}
