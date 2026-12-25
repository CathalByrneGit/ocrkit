package myna

import (
	"regexp"
	"slices"
	"strings"
	"unicode"
)

// Label clean-ups for cues the block model misses: position on the page, the
// shape of the text, and line height.
const (
	edgeTop, edgeBottom       = 0.08, 0.06
	edgeLines, edgeWords      = 3, 25
	pagenumTop, pagenumBottom = 0.10, 0.15
	furnTop, furnBottom       = 0.10, 0.12
	headTall                  = 1.4
	furnTall                  = 1.5
)

const wordEnd = `(?:$|[^\p{L}\p{Nd}_])`
const wordStart = `(?:^|[^\p{L}\p{Nd}_])`

var (
	furniture = regexp.MustCompile(`(?i)^\s*(page|p\.|pp\.|seite|página)?\s*[\p{Nd}ivxlc]{1,4}(\s*(/|of|de|von)\s*\p{Nd}{1,4})?\s*$|https?://|www\.|` +
		wordStart + `(doi` + wordEnd + `|issn` + wordEnd + `|vol\.?\s*\p{Nd}|no\.\s*\p{Nd}|copyright` + wordEnd + `)|©|` +
		wordStart + `\p{Nd}{1,2}[/.-]\p{Nd}{1,2}[/.-]\p{Nd}{2,4}` + wordEnd + `|` +
		wordStart + `(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\p{Nd}{1,2},?\s+(19|20)\p{Nd}\p{Nd}` + wordEnd)
	furnitureWide = regexp.MustCompile(`(?i)` + wordStart + `(том|№|nº|n°|vol\.?|no\.?)\s*\p{Nd}|please cite this article|contents lists available|` +
		`is a service provided by|downloaded from|all rights reserved|` + wordStart + `published online` + wordEnd + `|` +
		wordStart + `journal of` + wordEnd + `.*\p{Nd}{4}`)
	pageNumber = regexp.MustCompile(`(?i)^\s*(page|p\.|seite|página|стр\.?|[-–—])?\s*([\p{Nd}]{1,4}|[ivxlc]{1,6})\s*[-–—]?\s*$`)
	salutation = regexp.MustCompile(`(?i)^\s*(dear` + wordEnd + `|best regards|kind regards|warm regards|regards,|yours` + wordEnd +
		`|sincerely|respectfully|for and on behalf|with (best|kind|warm) (regards|wishes)|thank you,|thanks,|cordially)`)
	equationLabel = regexp.MustCompile(`^(\(\s*(\p{Nd}+[a-z]?(\.\p{Nd}+)*\.?|[A-Za-z]|[IVXivx]+|[A-Z]?\p{Nd}+(\.\p{Nd}+)*)\s*\)|\[\s*\p{Nd}+(\.\p{Nd}+)*\s*\]|\p{Nd}+(\.\p{Nd}+)*\.)$`)
)

func blockWords(segs []segment, b block) string {
	t := make([]string, len(b.segs))
	for i, k := range b.segs {
		t[i] = segs[k].text
	}
	return strings.TrimSpace(strings.Join(t, " "))
}

func blockLines(segs []segment, b block) int {
	seen := map[int]bool{}
	for _, i := range b.segs {
		seen[segs[i].line] = true
	}
	return len(seen)
}

// alone reports no other block between b and the nearer edge of the page.
func alone(blocks []block, k int, under bool) bool {
	b := blocks[k]
	for i, o := range blocks {
		if i == k || len(o.segs) == 0 || o.label == "page_furniture" {
			continue
		}
		if under && o.box[1] >= b.box[3]-2 || !under && o.box[3] <= b.box[1]+2 {
			return false
		}
	}
	return true
}

func oneOf(s string, of ...string) bool { return slices.Contains(of, s) }

func edgeFurniture(blocks []block, segs []segment, H float64) {
	top, bottom := edgeTop*H, (1-edgeBottom)*H
	if !slices.ContainsFunc(blocks, func(b block) bool {
		return oneOf(b.label, "text", "list", "table", "figure", "caption", "heading", "footnote", "equation") &&
			float64(b.box[3]) > top && float64(b.box[1]) < bottom
	}) {
		return // no body between
	}
	for i := range blocks {
		b := &blocks[i]
		if len(b.segs) == 0 || !(float64(b.box[3]) <= top || float64(b.box[1]) >= bottom) {
			continue
		}
		text := blockWords(segs, *b)
		lines, words := blockLines(segs, *b), len(strings.Fields(text))
		furn := furniture.MatchString(text)
		short := lines <= edgeLines && words <= edgeWords
		switch {
		case b.label == "page_furniture":
			b.locked = b.locked || furn
		case oneOf(b.label, "footnote", "caption") && furn && short:
			b.label, b.locked = "page_furniture", true
		case b.label == "text" || b.label == "heading":
			// a heading is furniture only when it reads like it
			if b.label == "heading" && !furn {
				continue
			}
			if short {
				b.label = "page_furniture"
				b.locked = b.locked || furn
			}
		}
	}
}

func pageNumbers(blocks []block, segs []segment, H float64) {
	for k := range blocks {
		b := &blocks[k]
		if !oneOf(b.label, "text", "heading", "page_furniture") || len(b.segs) == 0 || b.locked ||
			blockLines(segs, *b) != 1 || !pageNumber.MatchString(blockWords(segs, *b)) {
			continue
		}
		if float64(b.box[1]) >= (1-pagenumBottom)*H && alone(blocks, k, true) ||
			float64(b.box[3]) <= pagenumTop*H && alone(blocks, k, false) {
			b.label, b.locked = "page_furniture", true
		}
	}
}

func wideFurniture(blocks []block, segs []segment, H float64) {
	for k := range blocks {
		b := &blocks[k]
		if !oneOf(b.label, "text", "heading", "footnote", "caption") || len(b.segs) == 0 || b.locked {
			continue
		}
		text := blockWords(segs, *b)
		if blockLines(segs, *b) > 2 || len(strings.Fields(text)) > 25 || !(furniture.MatchString(text) || furnitureWide.MatchString(text)) {
			continue
		}
		if float64(b.box[1]) >= (1-furnBottom)*H && alone(blocks, k, true) ||
			float64(b.box[3]) <= furnTop*H && alone(blocks, k, false) {
			b.label, b.locked = "page_furniture", true
		}
	}
}

// displayBlocks gives each display formula in a text block a block of its own.
func displayBlocks(blocks []block, segs []segment) []block {
	var out []block
	for _, b := range blocks {
		var shown []int
		for _, i := range b.segs {
			if strings.HasPrefix(segs[i].text, "$$") {
				shown = append(shown, i)
			}
		}
		all := len(shown) == len(b.segs)
		if len(shown) == 0 || oneOf(b.label, "table", "figure", "equation") && all {
			if len(shown) > 0 && all {
				b.label = "equation"
			}
			out = append(out, b)
			continue
		}
		if b.label == "table" || b.label == "figure" {
			out = append(out, b)
			continue
		}
		label := map[int]int{} // an equation label on a formula's line, to it
		var labels []int
		for _, i := range shown {
			bi := segs[i].box
			for _, j := range b.segs {
				if _, ok := label[j]; ok || slices.Contains(shown, j) || !equationLabel.MatchString(strings.TrimSpace(segs[j].text)) {
					continue
				}
				bj := segs[j].box
				over := float64(min(bi[3], bj[3]) - max(bi[1], bj[1]))
				cx, wi := (float64(bj[0])+float64(bj[2]))/2, float64(bi[2]-bi[0])
				if over > 0.5*max(1, float64(bj[3]-bj[1])) && !(float64(bi[0])+0.25*wi <= cx && cx <= float64(bi[2])-0.25*wi) {
					label[j] = i
					labels = append(labels, j)
				}
			}
		}
		var run []int
		flush := func(as string) {
			if len(run) > 0 {
				out = append(out, block{label: as, segs: run, box: unionOf(boxesOfSegments(pick(segs, run)))})
				run = nil
			}
		}
		for _, i := range b.segs {
			if _, ok := label[i]; ok {
				continue
			}
			if !slices.Contains(shown, i) {
				run = append(run, i)
				continue
			}
			flush(b.label)
			run = []int{i}
			flush("equation")
			for _, j := range labels {
				if label[j] == i {
					run = append(run, j)
				}
			}
			flush("text")
		}
		flush(b.label)
	}
	return out
}

// wordEquations turns an "equation" of plain words into a heading or text.
func wordEquations(blocks []block, segs []segment) {
	for i := range blocks {
		b := &blocks[i]
		if b.label != "equation" || len(b.segs) == 0 {
			continue
		}
		text := blockWords(segs, *b)
		letters, ink, longest := 0, 0, 0
		for _, r := range text {
			if unicode.IsLetter(r) {
				letters++
			}
			if !unicode.IsSpace(r) {
				ink++
			}
		}
		words := strings.Fields(text)
		for _, w := range words {
			longest = max(longest, len([]rune(w)))
		}
		if text != "" && ink > 0 && float64(letters)/float64(ink) >= 0.8 && !strings.ContainsAny(text, `=+<>^_\/∑∫√≤≥±×`) && longest >= 4 {
			b.label = "text"
			if len(b.segs) == 1 && len(words) <= 6 {
				b.label = "heading"
			}
		}
	}
}

func listHeadings(blocks []block, segs []segment) {
	for i := range blocks {
		if b := &blocks[i]; b.label == "list" && len(b.segs) == 1 {
			t := strings.TrimSpace(segs[b.segs[0]].text)
			if r := []rune(t); len(r) > 0 && len(strings.Fields(t)) <= 10 && !strings.ContainsRune(".;,", r[len(r)-1]) {
				b.label = "heading"
			}
		}
	}
}

// tallHeadings makes headings of short lines in tall type.
func tallHeadings(blocks []block, segs []segment) {
	var hs []float64
	for _, s := range segs {
		if s.size != 0 {
			hs = append(hs, s.size)
		}
	}
	if len(hs) == 0 {
		return
	}
	mid := median(hs)
	for i := range blocks {
		b := &blocks[i]
		if b.label != "text" || len(b.segs) != 1 {
			continue
		}
		text := blockWords(segs, *b)
		if r := []rune(text); len(r) > 0 && len(strings.Fields(text)) <= 12 && !strings.ContainsRune(".,;", r[len(r)-1]) &&
			segs[b.segs[0]].size >= headTall*mid {
			b.label = "heading"
		}
	}
	for i := range blocks {
		b := &blocks[i]
		if b.label != "page_furniture" || len(b.segs) == 0 || b.locked {
			continue
		}
		var v []float64
		for _, k := range b.segs {
			v = append(v, segs[k].size)
		}
		if median(v) >= furnTall*mid {
			b.label = "heading"
		}
	}
}

func relabel(blocks []block, segs []segment, height int) []block {
	H := float64(height)
	edgeFurniture(blocks, segs, H)
	pageNumbers(blocks, segs, H)
	wideFurniture(blocks, segs, H)
	blocks = displayBlocks(blocks, segs)
	wordEquations(blocks, segs)
	listHeadings(blocks, segs)
	tallHeadings(blocks, segs)
	for i := range blocks {
		if b := &blocks[i]; b.label == "heading" && len(b.segs) > 0 && salutation.MatchString(blockWords(segs, *b)) {
			b.label = "text"
		}
	}
	return blocks
}
