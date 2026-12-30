package doc

import (
	"math"
	"regexp"
	"slices"
	"sort"
	"strings"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// scope is the part of a document a set of fields is searched in: the whole
// document, or the section under a heading such as "Bill to".
type scope struct {
	d    *Document
	ex   *Extraction
	full string
	// section lines, in reading order, for positional fallbacks (nil at top level)
	lines []ocr.Line
}

func newScope(d *Document, ex *Extraction, opt ExtractOptions) scope {
	return scope{d: d, ex: ex, full: d.Text()}
}

// fillSchema fills every field of s, to any depth. Values nest like the
// schema; Sources are keyed by dotted path ("bill_to.email", "items").
func fillSchema(d *Document, ex *Extraction, s *Schema, opt ExtractOptions) (map[string]any, map[string]FieldMatch) {
	vals := map[string]any{}
	src := map[string]FieldMatch{}
	root := newScope(d, ex, opt)
	fillFields(root, root, s.Fields, "", nil, vals, src, opt)
	return vals, src
}

func fillFields(sc, global scope, fields []*Field, prefix string, parent []string, vals map[string]any, src map[string]FieldMatch, opt ExtractOptions) {
	used := map[string]bool{}
	var pending []*Field
	// The "only entity of this type" fallback is a guess that is safe only when
	// one field of the type wants it. With several (date_received, decision_date,
	// ...) the same lone date would fill them all.
	scalarsOfType := map[string]int{}
	for _, f := range fields {
		if f.Type != "object" && f.Type != "array" {
			scalarsOfType[f.Type]++
		}
	}
	for _, f := range fields {
		path := joinPath(prefix, f.Name)
		switch {
		case f.Type == "object":
			vals[f.Name] = fillObject(sc, global, f, path, parent, src, opt)
		case f.Type == "array":
			v, m, ok := fillArray(sc.d, f, opt)
			if ok {
				vals[f.Name], src[path] = v, m
			} else {
				vals[f.Name], src[path] = []any{}, FieldMatch{Method: "missing"}
			}
		default:
			v, m, ok := fillScalar(sc, f, f.labels(), (sc.lines != nil || parent == nil) && scalarsOfType[f.Type] == 1, opt)
			if ok {
				vals[f.Name], src[path] = v, m
				used[norm(m.Raw)] = true
				continue
			}
			pending = append(pending, f)
		}
	}
	// Inside a section, unlabeled lines are often the value itself:
	// "Bill to / Acme Ltd / 1 Main St / Dublin".
	for _, f := range pending {
		path := joinPath(prefix, f.Name)
		if sc.lines != nil {
			if raw, ok := positional(sc.lines, f, used, opt); ok {
				v, _ := coerce(raw, f, opt)
				vals[f.Name], src[path] = v, FieldMatch{Method: "section", Raw: raw, Page: sc.d.Pages[0].Number}
				used[norm(raw)] = true
				continue
			}
		}
		// Last resort: the whole document, with labels qualified by the
		// parent ("bill to email"), never a bare entity guess.
		if parent != nil {
			if v, m, ok := fillScalar(global, f, qualified(parent, f), false, opt); ok {
				vals[f.Name], src[path] = v, m
				continue
			}
		}
		vals[f.Name], src[path] = nil, FieldMatch{Method: "missing"}
	}
}

// qualified combines parent and field labels: "bill to" + "email".
func qualified(parent []string, f *Field) []string {
	var out []string
	for _, p := range parent {
		for _, l := range f.labels() {
			out = append(out, strings.TrimSpace(camelToSpace(p)+" "+camelToSpace(l)))
		}
	}
	return out
}

func fillObject(sc, global scope, f *Field, path string, parent []string, src map[string]FieldMatch, opt ExtractOptions) map[string]any {
	obj := map[string]any{}
	labels := f.labels()
	if parent != nil {
		labels = append(labels, qualified(parent, f)...)
	}
	if sub, ok := findSection(sc.d, labels, opt); ok {
		fillFields(sub, global, f.Props, path, labels, obj, src, opt)
		return obj
	}
	// No heading for the object: its fields are searched where the parent's are.
	fillFields(sc, global, f.Props, path, labels, obj, src, opt)
	return obj
}

// fillScalar finds one value: key/value pairs, then labelled lines, then the
// field's pattern, then (when allowed) the only entity of the right type.
func fillScalar(sc scope, f *Field, labels []string, entities bool, opt ExtractOptions) (any, FieldMatch, bool) {
	best, bestScore := -1, 0.74
	for i, kv := range sc.ex.Pairs {
		for _, l := range labels {
			if s := labelScore(l, kv.Key); s > bestScore {
				if _, ok := coerce(kv.Value, f, opt); ok {
					best, bestScore = i, s
				}
			}
		}
	}
	if best >= 0 {
		kv := sc.ex.Pairs[best]
		v, _ := coerce(kv.Value, f, opt)
		return v, FieldMatch{Method: "key_value", Raw: kv.Value, Page: kv.Page}, true
	}
	if raw, page, ok := findByLabel(sc.d, f, labels, opt); ok {
		v, _ := coerce(raw, f, opt)
		return v, FieldMatch{Method: "label", Raw: raw, Page: page}, true
	}
	if f.re != nil {
		if m := f.re.FindStringSubmatch(sc.full); m != nil {
			raw := m[0]
			if len(m) > 1 {
				raw = m[1]
			}
			if v, ok := coerce(raw, f, opt); ok {
				return v, FieldMatch{Method: "pattern", Raw: raw, Page: sc.page()}, true
			}
		}
	}
	if entities {
		if e, ok := pickEntity(sc.ex.Entities, f); ok {
			v, _ := coerce(e.Text, f, opt)
			method := "entity"
			if sc.lines != nil { // the only one of its type in the section
				method = "section"
			}
			return v, FieldMatch{Method: method, Raw: e.Text, Page: e.Page}, true
		}
	}
	return nil, FieldMatch{}, false
}

func (sc scope) page() int {
	if sc.lines != nil && len(sc.d.Pages) == 1 {
		return sc.d.Pages[0].Number
	}
	return 0
}

var (
	nameWords    = map[string]bool{"name": true, "company": true, "organisation": true, "organization": true, "business": true, "vendor": true, "customer": true, "supplier": true, "client": true, "recipient": true, "payee": true}
	addressWords = map[string]bool{"address": true, "street": true, "location": true}
)

// positional takes a value from a section's unused lines by what the field
// is called: the first line for a name, the remaining plain lines for an
// address, else the first unused line of the right type.
func positional(lines []ocr.Line, f *Field, used map[string]bool, opt ExtractOptions) (string, bool) {
	var free []string
	for _, l := range lines {
		t := strings.TrimSpace(l.Text)
		if t == "" || used[norm(t)] || kvSplit.MatchString(t) {
			continue
		}
		free = append(free, t)
	}
	if len(free) == 0 {
		return "", false
	}
	plain := func(t string) bool {
		return !emailRe.MatchString(t) && !urlRe.MatchString(t) && !phoneRe.MatchString(t) && !domainish.MatchString(t)
	}
	toks := tokens(camelToSpace(f.Name))
	is := func(set map[string]bool) bool {
		for _, t := range toks {
			if set[t] {
				return true
			}
		}
		return false
	}
	switch {
	case f.Type != "string":
		for _, t := range free {
			if _, ok := coerce(t, f, opt); ok {
				return t, true
			}
		}
	case is(addressWords):
		var parts []string
		for i, t := range free {
			if plain(t) && (i > 0 || len(free) == 1 || looksAddress(t)) {
				parts = append(parts, t)
			}
		}
		if len(parts) > 0 {
			return strings.Join(parts, ", "), true
		}
	case is(nameWords):
		if plain(free[0]) {
			return free[0], true
		}
	}
	return "", false
}

// domainish matches a lone host-like token such as "billingGacme.example" (an email
// whose "@" OCR misread): it belongs to no address or name.
var domainish = regexp.MustCompile(`(?i)^\S+\.[a-z]{2,}$`)

var streetRe = regexp.MustCompile(`(?i)^\d+\s|\b(street|st|road|rd|avenue|ave|lane|ln|drive|dr|blvd|suite|floor|unit)\b`)

func looksAddress(s string) bool { return streetRe.MatchString(s) }

// findSection finds a line that starts with one of labels ("Bill to",
// "Bill to: Acme Ltd") and returns the lines under it as a scope of their
// own: the rest of the heading line, then the lines directly below in the
// same column until a gap or the next heading.
func findSection(d *Document, labels []string, opt ExtractOptions) (scope, bool) {
	for _, p := range d.Pages {
		hi, rest := -1, ""
		bestLen := 0
		for li, l := range p.Lines {
			low := norm(l.Text)
			for _, lab := range labels {
				ls := norm(camelToSpace(lab))
				if ls == "" || !strings.HasPrefix(low, ls) || len(ls) <= bestLen {
					continue
				}
				tail := low[len(ls):]
				if tail != "" && !strings.ContainsAny(tail[:1], ": -–#") {
					continue
				}
				hi, bestLen = li, len(ls)
				rest = strings.TrimLeft(strings.TrimSpace(l.Text)[min(len(ls), len(strings.TrimSpace(l.Text))):], " :#-–\t")
			}
		}
		if hi < 0 {
			continue
		}
		head := p.Lines[hi]
		hb := head.BBox
		lh := hb.H()
		var lines []ocr.Line
		if rest != "" {
			lines = append(lines, ocr.Line{Text: rest, Confidence: head.Confidence, BBox: hb, Box: head.Box, DetScore: head.DetScore})
		}
		// lines below, same column
		colX0 := hb.X0 - lh
		colX1 := math.Max(hb.X1, hb.X0+0.35*float64(p.Width))
		// a line on the heading's own row, to its right, is the next panel
		// ("Ship to" beside "Bill to"): the column ends where it starts
		for li, l := range p.Lines {
			if cy := (l.BBox.Y0 + l.BBox.Y1) / 2; li != hi && cy > hb.Y0 && cy < hb.Y1 && l.BBox.X0 >= hb.X1 {
				colX1 = math.Min(colX1, l.BBox.X0-1)
			}
		}
		// a table under the panel ends it, however close it starts. Panels
		// set side by side ("Bill to" beside "Ship to") read as a table that
		// holds the heading itself; that one is the panel, not an end.
		inTable := map[int]bool{}
		for _, b := range p.Blocks {
			if b.Type == Table && !slices.Contains(b.Lines, hi) {
				for _, li := range b.Lines {
					inTable[li] = true
				}
			}
		}
		var below []int
		for li, l := range p.Lines {
			// below the heading: the line's middle, not its top, as tightly set
			// lines have boxes that overlap the heading's by a few pixels
			if li == hi || (l.BBox.Y0+l.BBox.Y1)/2 < hb.Y1-0.2*lh || l.BBox.X0 < colX0 || l.BBox.X0 > colX1 {
				continue
			}
			below = append(below, li)
		}
		sort.Slice(below, func(i, j int) bool { return p.Lines[below[i]].BBox.Y0 < p.Lines[below[j]].BBox.Y0 })
		bottom := hb.Y1
		for _, li := range below {
			l := p.Lines[li]
			if l.BBox.Y0-bottom > 1.2*lh || len(lines) >= 10 || isSectionHead(l.Text) || inTable[li] {
				break
			}
			lines = append(lines, l)
			bottom = math.Max(bottom, l.BBox.Y1)
		}
		if len(lines) == 0 {
			continue
		}
		sub := Analyze([]*ocr.Result{{Width: p.Width, Height: p.Height, Lines: lines}})
		sub.Pages[0].Number = p.Number
		ex := &Extraction{Pairs: keyValues(sub), Entities: entities(sub, opt)}
		return scope{d: sub, ex: ex, full: sub.Text(), lines: lines}, true
	}
	return scope{}, false
}

// isSectionHead: a short line ending in ":" ("Ship to:"), the start of the
// next block.
func isSectionHead(s string) bool {
	s = strings.TrimSpace(s)
	return strings.HasSuffix(s, ":") && wordCount(s) <= 4
}

// ---------- arrays ----------

type leaf struct {
	path   []string
	f      *Field
	labels []string
}

// leaves flattens an object element into its scalar paths, so a nested row
// like {"product": {"sku", "name"}, "qty"} maps onto flat table columns.
func leaves(f *Field, path []string, parent []string) []leaf {
	var out []leaf
	for _, p := range f.Props {
		pp := append(append([]string{}, path...), p.Name)
		labels := p.labels()
		for _, q := range parent {
			for _, l := range p.labels() {
				labels = append(labels, camelToSpace(q)+" "+camelToSpace(l))
			}
		}
		if p.Type == "object" {
			out = append(out, leaves(p, pp, p.labels())...)
			continue
		}
		out = append(out, leaf{pp, p, labels})
	}
	return out
}

func fillArray(d *Document, f *Field, opt ExtractOptions) (any, FieldMatch, bool) {
	switch {
	case f.Elem == nil || (f.Elem.Type == "object" && len(f.Elem.Props) == 0):
		rows, raw, ok := fillTable(d, nil, opt)
		return rows, FieldMatch{Method: "table", Raw: raw}, ok
	case f.Elem.Type == "object":
		rows, raw, ok := fillTable(d, leaves(f.Elem, nil, nil), opt)
		return rows, FieldMatch{Method: "table", Raw: raw}, ok
	case f.Elem.Type == "array":
		return nil, FieldMatch{}, false
	default:
		items, m, ok := fillList(d, f, opt)
		return items, m, ok
	}
}

func fillTable(d *Document, ls []leaf, opt ExtractOptions) ([]map[string]any, string, bool) {
	tables := d.Tables()
	if len(tables) == 0 {
		return nil, "", false
	}
	bestT, bestScore := -1, -1.0
	for ti, t := range tables {
		score := 0.0
		for _, l := range ls {
			for _, h := range t[0] {
				if bestLabel(l.labels, h) >= 0.5 {
					score++
					break
				}
			}
		}
		score += float64(len(t)) * 0.01 // prefer bigger tables on ties
		if score > bestScore {
			bestT, bestScore = ti, score
		}
	}
	t := tables[bestT]
	header := t[0]
	raw := strings.Join(header, " | ")
	var rows []map[string]any
	if len(ls) == 0 { // untyped: rows keyed by the table's own headers
		for _, r := range t[1:] {
			obj := map[string]any{}
			for c, h := range header {
				if c < len(r) {
					obj[h] = r[c]
				}
			}
			rows = append(rows, obj)
		}
		return rows, raw, true
	}
	colFor := map[int]int{}
	taken := map[int]bool{}
	for i, l := range ls {
		best, bs := -1, 0.49
		for c, h := range header {
			if s := bestLabel(l.labels, h); s > bs && !taken[c] {
				best, bs = c, s
			}
		}
		if best >= 0 {
			colFor[i] = best
			taken[best] = true
		}
	}
	if len(colFor) == 0 {
		return nil, "", false
	}
	for _, r := range t[1:] {
		obj := map[string]any{}
		empty := true
		for i, l := range ls {
			var v any
			if c, ok := colFor[i]; ok && c < len(r) {
				if cv, ok := coerce(r[c], l.f, opt); ok {
					v, empty = cv, false
				}
			}
			setPath(obj, l.path, v)
		}
		if !empty {
			rows = append(rows, obj)
		}
	}
	// headers that match but no row that reads is no table: report the
	// field missing rather than an empty list with the header's confidence
	return rows, raw, len(rows) > 0
}

func bestLabel(labels []string, header string) float64 {
	best := 0.0
	for _, l := range labels {
		best = math.Max(best, labelScore(l, header))
	}
	return best
}

func setPath(obj map[string]any, path []string, v any) {
	for _, k := range path[:len(path)-1] {
		next, ok := obj[k].(map[string]any)
		if !ok {
			next = map[string]any{}
			obj[k] = next
		}
		obj = next
	}
	obj[path[len(path)-1]] = v
}

// fillList fills an array of scalars ("tags": ["string"]) from a bulleted
// list under a matching heading, else a matching table column, else any
// list whose items all have the element's type.
func fillList(d *Document, f *Field, opt ExtractOptions) ([]any, FieldMatch, bool) {
	labels := f.labels()
	collect := func(items []string) []any {
		var out []any
		for _, it := range items {
			it = listRe.ReplaceAllString(it, "")
			if v, ok := coerce(it, f.Elem, opt); ok {
				out = append(out, v)
			}
		}
		return out
	}
	var fallback []any
	var fbRaw string
	var fbPage int
	for _, p := range d.Pages {
		for bi, b := range p.Blocks {
			if b.Type != List {
				continue
			}
			// the block before it (heading or "Tags:" line) names the list
			if bi > 0 {
				prev := p.Blocks[bi-1]
				title := prev.Text
				if prev.Type == List && len(prev.Items) > 0 {
					title = prev.Items[len(prev.Items)-1]
				}
				if lines := strings.Split(title, "\n"); len(lines) > 0 {
					title = strings.TrimRight(lines[len(lines)-1], ": ")
				}
				if bestLabel(labels, title) >= 0.74 {
					if out := collect(b.Items); len(out) > 0 {
						return out, FieldMatch{Method: "list", Raw: b.Items[0], Page: p.Number}, true
					}
				}
			}
			if fallback == nil && f.Elem.Type != "string" {
				if out := collect(b.Items); len(out) == len(b.Items) && len(out) > 0 {
					fallback, fbRaw, fbPage = out, b.Items[0], p.Number
				}
			}
		}
	}
	for _, t := range d.Tables() {
		for c, h := range t[0] {
			if bestLabel(labels, h) < 0.74 {
				continue
			}
			var col []string
			for _, r := range t[1:] {
				if c < len(r) {
					col = append(col, r[c])
				}
			}
			if out := collect(col); len(out) > 0 {
				return out, FieldMatch{Method: "table", Raw: strings.Join(t[0], " | ")}, true
			}
		}
	}
	if fallback != nil {
		return fallback, FieldMatch{Method: "list", Raw: fbRaw, Page: fbPage}, true
	}
	return nil, FieldMatch{}, false
}
