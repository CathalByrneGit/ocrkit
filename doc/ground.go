package doc

import (
	"strings"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// methodWeight scales OCR confidence by how reliable each way of finding a
// value is: an explicit "Key: value" pair is stronger evidence than the only
// date on the page.
var methodWeight = map[string]float64{
	"key_value": 1.0, "label": 0.95, "table": 0.92, "pattern": 0.9, "list": 0.9, "section": 0.85, "entity": 0.75,
}

// ground attaches a citation (page, box, source line) and a confidence to
// every filled field, and flags fields for review.
func ground(d *Document, ex *Extraction, opt ExtractOptions) {
	for name, m := range ex.Sources {
		m.Confidence = 0
		if m.Method == "missing" { // asked for but not found
			m.Review = true
			ex.Sources[name] = m
			continue
		}
		if m.Method == "table" {
			if page, box, conf, ok := locateTable(d, m.Raw); ok {
				m.Page, m.BBox = page, &box
				m.Confidence = round2(conf * methodWeight[m.Method])
			}
			m.Review = opt.ReviewBelow > 0 && m.Confidence < opt.ReviewBelow
			ex.Sources[name] = m
			continue
		}
		if page, box, line, conf, ok := locate(d, m.Raw, m.Page); ok {
			m.Page, m.BBox, m.Line = page, &box, line
			m.Confidence = round2(conf * methodWeight[m.Method])
		} else if page, box, line, conf, ok := locateParts(d, m.Raw, m.Page); ok {
			m.Page, m.BBox, m.Line = page, &box, line
			m.Confidence = round2(conf * methodWeight[m.Method])
		} else if w, ok := methodWeight[m.Method]; ok {
			m.Confidence = round2(0.6 * w) // found but not traceable to a line
		}
		m.Review = opt.ReviewBelow > 0 && m.Confidence < opt.ReviewBelow
		ex.Sources[name] = m
	}
}

// locateParts cites a value joined from several lines ("1 Main Street,
// Dublin"): every part must be found on one page; the box is their union and
// the confidence the lowest of their lines.
func locateParts(d *Document, raw string, page int) (int, ocr.Rect, string, float64, bool) {
	parts := strings.Split(raw, ", ")
	if len(parts) < 2 {
		return 0, ocr.Rect{}, "", 0, false
	}
	var box ocr.Rect
	var lines []string
	conf := 1.0
	for i, part := range parts {
		pg, b, line, c, ok := locate(d, part, page)
		if !ok || (i > 0 && pg != page) {
			return 0, ocr.Rect{}, "", 0, false
		}
		if i == 0 {
			page, box = pg, b
		} else {
			box = box.Union(b)
		}
		lines = append(lines, line)
		conf = min(conf, c)
	}
	return page, box, strings.Join(lines, " / "), conf, true
}

func round2(f float64) float64 { return float64(int(f*100+0.5)) / 100 }

// locate finds raw in the OCR lines, preferring page (when non-zero), and
// returns the tightest box: the matching words when word boxes exist,
// else the whole line.
func locate(d *Document, raw string, page int) (int, ocr.Rect, string, float64, bool) {
	needle := norm(raw)
	if needle == "" {
		return 0, ocr.Rect{}, "", 0, false
	}
	for pass := 0; pass < 2; pass++ {
		for _, p := range d.Pages {
			if (pass == 0) != (page == 0 || p.Number == page) {
				continue
			}
			for _, l := range p.Lines {
				if !strings.Contains(norm(l.Text), needle) {
					continue
				}
				box := l.BBox
				if wb, ok := wordSpan(l.Words, needle); ok {
					box = wb
				}
				return p.Number, box, l.Text, float64(l.Confidence), true
			}
		}
	}
	return 0, ocr.Rect{}, "", 0, false
}

// wordSpan returns the union box of the shortest run of words whose joined
// text contains needle.
func wordSpan(words []ocr.Word, needle string) (ocr.Rect, bool) {
	for n := 1; n <= len(words); n++ {
		for i := 0; i+n <= len(words); i++ {
			var b strings.Builder
			for _, w := range words[i : i+n] {
				b.WriteString(w.Text)
				b.WriteByte(' ')
			}
			if strings.Contains(norm(b.String()), needle) {
				box := words[i].BBox
				for _, w := range words[i+1 : i+n] {
					box = box.Union(w.BBox)
				}
				return box, true
			}
		}
	}
	return ocr.Rect{}, false
}

func norm(s string) string { return strings.Join(strings.Fields(strings.ToLower(s)), " ") }

// locateTable finds the table block whose header is raw ("A | B | C") and
// returns its box and the mean confidence of its lines.
func locateTable(d *Document, raw string) (int, ocr.Rect, float64, bool) {
	for _, p := range d.Pages {
		for _, b := range p.Blocks {
			if b.Type != Table || len(b.Rows) == 0 || strings.Join(b.Rows[0], " | ") != raw {
				continue
			}
			sum := 0.0
			for _, li := range b.Lines {
				sum += float64(p.Lines[li].Confidence)
			}
			conf := 0.0
			if len(b.Lines) > 0 {
				conf = sum / float64(len(b.Lines))
			}
			return p.Number, b.BBox, conf, true
		}
	}
	return 0, ocr.Rect{}, 0, false
}
