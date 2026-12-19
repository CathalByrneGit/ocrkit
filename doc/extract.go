package doc

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/ocrkit/ocrkit/ocr"
)

// KV is a key/value pair found in the document.
type KV struct {
	Key   string   `json:"key"`
	Value string   `json:"value"`
	Page  int      `json:"page"`
	BBox  ocr.Rect `json:"bbox"`
}

// Entity is a typed value detected in the text.
type Entity struct {
	Type       string `json:"type"` // email, url, phone, date, money, percent, iban
	Text       string `json:"text"`
	Normalized any    `json:"normalized,omitempty"`
	Page       int    `json:"page"`
	Line       int    `json:"line"`
}

// Extraction is the result of automatic + schema-driven extraction.
type Extraction struct {
	Fields   map[string]any        `json:"fields,omitempty"`
	Sources  map[string]FieldMatch `json:"sources,omitempty"`
	Pairs    []KV                  `json:"key_values"`
	Entities []Entity              `json:"entities"`
	Tables   [][][]string          `json:"tables"`
}

// FieldMatch explains where a schema field's value came from.
type FieldMatch struct {
	Method string `json:"method"` // key_value, label, table, entity, pattern
	Raw    string `json:"raw"`
	Page   int    `json:"page,omitempty"`
	// Citation: where on the page the value was read, so it can be checked.
	BBox *ocr.Rect `json:"bbox,omitempty"`
	Line string    `json:"line,omitempty"` // the OCR line the value came from
	// Confidence combines OCR confidence with how the value was found.
	Confidence float64 `json:"confidence"`
	Review     bool    `json:"review,omitempty"` // below the review threshold
}

// ExtractOptions tunes extraction.
type ExtractOptions struct {
	DayFirst bool // interpret 03/04/2024 as 3 April (default true via DefaultExtractOptions)
	// ReviewBelow flags fields whose confidence is under this value.
	ReviewBelow float64
}

// DefaultExtractOptions returns the defaults.
func DefaultExtractOptions() ExtractOptions { return ExtractOptions{DayFirst: true, ReviewBelow: 0.8} }

// Extract runs automatic extraction and, when schema != nil, fills its fields.
func Extract(d *Document, schema *Schema, opt ExtractOptions) *Extraction {
	ex := &Extraction{Pairs: keyValues(d), Entities: entities(d, opt), Tables: d.Tables()}
	if ex.Pairs == nil {
		ex.Pairs = []KV{}
	}
	if ex.Entities == nil {
		ex.Entities = []Entity{}
	}
	if ex.Tables == nil {
		ex.Tables = [][][]string{}
	}
	if schema != nil {
		ex.Fields, ex.Sources = fillSchema(d, ex, schema, opt)
		ground(d, ex, opt)
	}
	return ex
}

// ---------- key/value pairs ----------

var kvSplit = regexp.MustCompile(`^\s*([^:：]{1,40}?)\s*[:：]\s*(.+)$`)

func keyValues(d *Document) []KV {
	var out []KV
	for _, p := range d.Pages {
		for _, b := range p.Blocks {
			switch b.Type {
			case Paragraph, List:
				texts := strings.Split(b.Text, "\n")
				if b.Type == List {
					texts = b.Items
				}
				for _, t := range texts {
					for _, seg := range strings.Split(t, "    ") { // wide gaps separate cells
						if m := kvSplit.FindStringSubmatch(seg); m != nil && wordCount(m[1]) <= 6 && !strings.Contains(m[1], "http") {
							out = append(out, KV{Key: strings.TrimSpace(m[1]), Value: strings.TrimSpace(m[2]), Page: p.Number, BBox: b.BBox})
						}
					}
				}
			case Table:
				for _, r := range b.Rows {
					// "Label | Value" rows in two-column tables, or "Label:" cells
					for c := 0; c+1 < len(r); c++ {
						k := strings.TrimSpace(r[c])
						if strings.HasSuffix(k, ":") || (len(r) == 2 && c == 0 && wordCount(k) <= 4 && r[1] != "") {
							out = append(out, KV{Key: strings.TrimRight(k, ": "), Value: strings.TrimSpace(r[c+1]), Page: p.Number, BBox: b.BBox})
						} else if m := kvSplit.FindStringSubmatch(k); m != nil {
							out = append(out, KV{Key: m[1], Value: m[2], Page: p.Number, BBox: b.BBox})
						}
					}
				}
			}
		}
	}
	return out
}

func wordCount(s string) int { return len(strings.Fields(s)) }

// ---------- entities ----------

var (
	emailRe   = regexp.MustCompile(`[A-Za-z0-9._%+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+`)
	urlRe     = regexp.MustCompile(`(?i)\b(?:https?://|www\.)[^\s<>"]+[^\s<>".,;:)]`)
	moneyRe   = regexp.MustCompile(`(?i)(?:([$€£¥₹]|USD|EUR|GBP|CHF|JPY|INR|AUD|CAD)\s?(-?\d{1,3}(?:[,.\s]\d{3})*(?:[.,]\d{1,2})?|-?\d+(?:[.,]\d{1,2})?)|(-?\d{1,3}(?:[,.]\d{3})*(?:[.,]\d{2})|-?\d+[.,]\d{2})\s?([$€£]|USD|EUR|GBP|CHF))`)
	percentRe = regexp.MustCompile(`-?\d+(?:[.,]\d+)?\s?%`)
	ibanRe    = regexp.MustCompile(`\b[A-Z]{2}\d{2}(?:\s?[A-Z0-9]{4}){2,7}(?:\s?[A-Z0-9]{1,4})?\b`)
	phoneRe   = regexp.MustCompile(`(?:\+|\b)\d[\d\s().\-]{6,}\d\b`)
	dateNumRe = regexp.MustCompile(`\b(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{1,4})\b`)
	dateTxtRe = regexp.MustCompile(`(?i)\b(?:(\d{1,2})(?:st|nd|rd|th)?[\s\-]+([A-Za-z]{3,9})\.?,?[\s\-]+(\d{4})|([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4}))\b`)
)

var currencySym = map[string]string{"$": "USD", "€": "EUR", "£": "GBP", "¥": "JPY", "₹": "INR"}

func entities(d *Document, opt ExtractOptions) []Entity {
	var out []Entity
	for _, p := range d.Pages {
		for li, l := range p.Lines {
			t := l.Text
			add := func(typ, txt string, norm any) {
				out = append(out, Entity{Type: typ, Text: txt, Normalized: norm, Page: p.Number, Line: li})
			}
			for _, m := range emailRe.FindAllString(t, -1) {
				add("email", m, strings.ToLower(m))
			}
			for _, m := range urlRe.FindAllString(t, -1) {
				if !strings.Contains(m, "@") {
					add("url", m, nil)
				}
			}
			for _, m := range moneyRe.FindAllString(t, -1) {
				if v, cur, ok := ParseMoney(m); ok {
					add("money", strings.TrimSpace(m), map[string]any{"amount": v, "currency": cur})
				}
			}
			for _, m := range percentRe.FindAllString(t, -1) {
				if v, err := strconv.ParseFloat(strings.ReplaceAll(strings.TrimSpace(strings.TrimSuffix(strings.TrimSpace(m), "%")), ",", "."), 64); err == nil {
					add("percent", m, v)
				}
			}
			dates := map[string]bool{}
			for _, m := range append(dateNumRe.FindAllString(t, -1), dateTxtRe.FindAllString(t, -1)...) {
				if iso, ok := ParseDate(m, opt.DayFirst); ok {
					add("date", m, iso)
					dates[m] = true
				}
			}
			for _, m := range ibanRe.FindAllString(t, -1) {
				add("iban", m, strings.ReplaceAll(m, " ", ""))
			}
			for _, loc := range phoneRe.FindAllStringIndex(t, -1) {
				m := t[loc[0]:loc[1]]
				if loc[0] > 0 { // part of an identifier like INV-2024-0042
					if c := t[loc[0]-1]; c == '-' || c == '/' || c == '_' || unicode.IsLetter(rune(c)) || unicode.IsDigit(rune(c)) {
						continue
					}
				}
				digits := 0
				for _, r := range m {
					if unicode.IsDigit(r) {
						digits++
					}
				}
				if digits < 8 || digits > 15 || dates[m] || dateNumRe.MatchString(m) || moneyRe.MatchString(m) {
					continue
				}
				add("phone", strings.TrimSpace(m), nil)
			}
		}
	}
	return out
}

// ParseMoney parses amounts like "$1,234.50", "1.234,50 €", "EUR 12".
func ParseMoney(s string) (float64, string, bool) {
	cur := ""
	num := strings.Builder{}
	for _, r := range s {
		switch {
		case unicode.IsDigit(r) || r == '.' || r == ',' || r == '-':
			num.WriteRune(r)
		case r == ' ':
		default:
			if c, ok := currencySym[string(r)]; ok {
				cur = c
			}
		}
	}
	up := strings.ToUpper(s)
	for _, c := range []string{"USD", "EUR", "GBP", "CHF", "JPY", "INR", "AUD", "CAD"} {
		if strings.Contains(up, c) {
			cur = c
		}
	}
	v, ok := parseNumber(num.String())
	return v, cur, ok
}

// parseNumber handles both 1,234.56 and 1.234,56 conventions.
func parseNumber(s string) (float64, bool) {
	s = strings.Trim(s, ".,")
	if s == "" {
		return 0, false
	}
	lastDot, lastComma := strings.LastIndex(s, "."), strings.LastIndex(s, ",")
	dec := byte(0)
	switch {
	case lastDot >= 0 && lastComma >= 0:
		if lastDot > lastComma {
			dec = '.'
		} else {
			dec = ','
		}
	case lastDot >= 0 || lastComma >= 0:
		i := max(lastDot, lastComma)
		sep := s[i]
		if len(s)-i-1 != 3 || strings.Count(s, string(sep)) == 1 && len(s)-i-1 <= 2 {
			dec = sep
		}
		if len(s)-i-1 == 3 && strings.Count(s, string(sep)) == 1 && i <= 3 {
			dec = 0 // 1,234 -> thousands
		}
	}
	var b strings.Builder
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c >= '0' && c <= '9', c == '-':
			b.WriteByte(c)
		case c == dec:
			b.WriteByte('.')
		}
	}
	v, err := strconv.ParseFloat(b.String(), 64)
	return v, err == nil
}

var months = map[string]int{"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}

// ParseDate converts common date formats to ISO-8601 (YYYY-MM-DD).
func ParseDate(s string, dayFirst bool) (string, bool) {
	valid := func(y, m, d int) (string, bool) {
		if y < 100 {
			y += 2000
		}
		t := time.Date(y, time.Month(m), d, 0, 0, 0, 0, time.UTC)
		if m < 1 || m > 12 || d < 1 || t.Day() != d || y < 1900 || y > 2200 {
			return "", false
		}
		return t.Format("2006-01-02"), true
	}
	if m := dateNumRe.FindStringSubmatch(s); m != nil {
		a, _ := strconv.Atoi(m[1])
		b, _ := strconv.Atoi(m[2])
		c, _ := strconv.Atoi(m[3])
		if len(m[1]) == 4 { // Y-M-D
			return valid(a, b, c)
		}
		if len(m[3]) != 4 && len(m[3]) != 2 {
			return "", false
		}
		switch {
		case a > 12:
			return valid(c, b, a)
		case b > 12:
			return valid(c, a, b)
		case dayFirst:
			return valid(c, b, a)
		default:
			return valid(c, a, b)
		}
	}
	if m := dateTxtRe.FindStringSubmatch(s); m != nil {
		day, mon, yr := m[1], m[2], m[3]
		if day == "" {
			mon, day, yr = m[4], m[5], m[6]
		}
		mm, ok := months[strings.ToLower(mon)]
		if !ok && len(mon) >= 3 {
			mm, ok = months[strings.ToLower(mon[:3])]
		}
		if !ok {
			return "", false
		}
		d, _ := strconv.Atoi(day)
		y, _ := strconv.Atoi(yr)
		return valid(y, mm, d)
	}
	return "", false
}

// ---------- schema ----------

// Field describes one value to extract.
type Field struct {
	Name        string            `json:"-"`
	Type        string            `json:"type"` // string, number, integer, money, date, email, phone, boolean, array
	Labels      []string          `json:"labels,omitempty"`
	Pattern     string            `json:"pattern,omitempty"`
	Description string            `json:"description,omitempty"`
	Items       map[string]*Field `json:"-"` // for arrays of objects (table rows)
	re          *regexp.Regexp
}

// Schema is an ordered set of fields.
type Schema struct {
	Fields []*Field
}

// ParseSchema accepts three formats:
//
//	{"invoice_number": "string", "total": "money"}
//	{"fields": {"total": {"type": "money", "labels": ["amount due"]}}}
//	JSON Schema: {"type": "object", "properties": {"total": {"type": "number"}}}
func ParseSchema(data []byte) (*Schema, error) {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}
	if p, ok := raw["properties"]; ok {
		return parseFieldMap(p)
	}
	if f, ok := raw["fields"]; ok {
		return parseFieldMap(f)
	}
	return parseFieldMap(data)
}

func parseFieldMap(data []byte) (*Schema, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}
	// preserve key order
	order := jsonKeyOrder(data)
	s := &Schema{}
	for _, name := range order {
		f, err := parseField(name, m[name])
		if err != nil {
			return nil, err
		}
		s.Fields = append(s.Fields, f)
	}
	return s, nil
}

func parseField(name string, raw json.RawMessage) (*Field, error) {
	f := &Field{Name: name}
	var typ string
	if json.Unmarshal(raw, &typ) == nil {
		f.Type = typ
	} else {
		var obj struct {
			Type        any             `json:"type"`
			Format      string          `json:"format"`
			Labels      []string        `json:"labels"`
			Aliases     []string        `json:"aliases"`
			Pattern     string          `json:"pattern"`
			Description string          `json:"description"`
			Items       json.RawMessage `json:"items"`
		}
		if err := json.Unmarshal(raw, &obj); err != nil {
			return nil, fmt.Errorf("schema field %s: %w", name, err)
		}
		switch t := obj.Type.(type) {
		case string:
			f.Type = t
		case []any: // ["string","null"]
			for _, x := range t {
				if s, ok := x.(string); ok && s != "null" {
					f.Type = s
				}
			}
		}
		if obj.Format == "date" || obj.Format == "date-time" {
			f.Type = "date"
		} else if obj.Format == "email" {
			f.Type = "email"
		}
		f.Labels = append(obj.Labels, obj.Aliases...)
		f.Pattern, f.Description = obj.Pattern, obj.Description
		if len(obj.Items) > 0 {
			var items map[string]json.RawMessage
			json.Unmarshal(obj.Items, &items)
			if p, ok := items["properties"]; ok {
				obj.Items = p
			}
			sub, err := parseFieldMap(obj.Items)
			if err == nil {
				f.Items = map[string]*Field{}
				for _, sf := range sub.Fields {
					f.Items[sf.Name] = sf
				}
			}
			if f.Type == "" {
				f.Type = "array"
			}
		}
	}
	if f.Type == "" {
		f.Type = "string"
	}
	if f.Pattern != "" {
		re, err := regexp.Compile(f.Pattern)
		if err != nil {
			return nil, fmt.Errorf("schema field %s: bad pattern: %w", name, err)
		}
		f.re = re
	}
	return f, nil
}

func jsonKeyOrder(data []byte) []string {
	dec := json.NewDecoder(strings.NewReader(string(data)))
	var keys []string
	depth := 0
	expectKey := false
	for {
		tok, err := dec.Token()
		if err != nil {
			break
		}
		switch v := tok.(type) {
		case json.Delim:
			switch v {
			case '{':
				depth++
				expectKey = depth == 1
			case '}':
				depth--
				expectKey = depth == 1
			case '[':
				depth++
			case ']':
				depth--
				expectKey = depth == 1
			}
		case string:
			if depth == 1 && expectKey {
				keys = append(keys, v)
				expectKey = false
				continue
			}
			expectKey = depth == 1
		default:
			expectKey = depth == 1
		}
	}
	return keys
}

// ---------- schema filling ----------

var tokSplit = regexp.MustCompile(`[^\p{L}\p{N}#]+`)

func tokens(s string) []string {
	s = camelToSpace(s)
	var out []string
	for _, t := range tokSplit.Split(strings.ToLower(s), -1) {
		switch t {
		case "":
			continue
		case "number", "num", "nr", "no", "#":
			t = "no"
		case "the", "of", "a":
			continue
		}
		out = append(out, t)
	}
	return out
}

func camelToSpace(s string) string {
	var b strings.Builder
	rs := []rune(s)
	for i, r := range rs {
		if i > 0 && unicode.IsUpper(r) && unicode.IsLower(rs[i-1]) {
			b.WriteRune(' ')
		}
		b.WriteRune(r)
	}
	return strings.ReplaceAll(b.String(), "_", " ")
}

// labelScore: fraction of label tokens present in key tokens (in order not required).
func labelScore(label, key string) float64 {
	lt, kt := tokens(label), tokens(key)
	if len(lt) == 0 || len(kt) == 0 {
		return 0
	}
	set := map[string]bool{}
	for _, t := range kt {
		set[t] = true
	}
	hit := 0
	for _, t := range lt {
		if set[t] {
			hit++
		}
	}
	s := float64(hit) / float64(len(lt))
	// penalise keys with many extra words
	s -= 0.05 * float64(max(0, len(kt)-len(lt)))
	return s
}

func (f *Field) labels() []string {
	l := append([]string{f.Name}, f.Labels...)
	return l
}

func fillSchema(d *Document, ex *Extraction, s *Schema, opt ExtractOptions) (map[string]any, map[string]FieldMatch) {
	vals := map[string]any{}
	src := map[string]FieldMatch{}
	full := d.Text()
	for _, f := range s.Fields {
		if f.Type == "array" || f.Type == "table" {
			if rows, raw := fillArray(d, f, opt); rows != nil {
				vals[f.Name] = rows
				src[f.Name] = FieldMatch{Method: "table", Raw: raw}
			} else {
				vals[f.Name] = []any{}
			}
			continue
		}
		var found bool
		// 1. key/value pairs
		best, bestScore := -1, 0.74
		for i, kv := range ex.Pairs {
			for _, l := range f.labels() {
				if sc := labelScore(l, kv.Key); sc > bestScore {
					if _, ok := coerce(kv.Value, f, opt); ok {
						best, bestScore = i, sc
					}
				}
			}
		}
		if best >= 0 {
			v, _ := coerce(ex.Pairs[best].Value, f, opt)
			vals[f.Name], src[f.Name] = v, FieldMatch{Method: "key_value", Raw: ex.Pairs[best].Value, Page: ex.Pairs[best].Page}
			found = true
		}
		// 2. labelled lines: "Total due 45.00", or label line with value to the right/below
		if !found {
			if raw, page, ok := findByLabel(d, f, opt); ok {
				v, _ := coerce(raw, f, opt)
				vals[f.Name], src[f.Name] = v, FieldMatch{Method: "label", Raw: raw, Page: page}
				found = true
			}
		}
		// 3. explicit regex
		if !found && f.re != nil {
			if m := f.re.FindStringSubmatch(full); m != nil {
				raw := m[0]
				if len(m) > 1 {
					raw = m[1]
				}
				if v, ok := coerce(raw, f, opt); ok {
					vals[f.Name], src[f.Name] = v, FieldMatch{Method: "pattern", Raw: raw}
					found = true
				}
			}
		}
		// 4. typed entity fallback
		if !found {
			if e, ok := pickEntity(ex.Entities, f); ok {
				v, _ := coerce(e.Text, f, opt)
				vals[f.Name], src[f.Name] = v, FieldMatch{Method: "entity", Raw: e.Text, Page: e.Page}
				found = true
			}
		}
		if !found {
			vals[f.Name] = nil
		}
	}
	return vals, src
}

func findByLabel(d *Document, f *Field, opt ExtractOptions) (string, int, bool) {
	type cand struct {
		raw   string
		page  int
		score float64
	}
	var best *cand
	for _, p := range d.Pages {
		for li, l := range p.Lines {
			low := strings.ToLower(l.Text)
			for _, lab := range f.labels() {
				ls := strings.ToLower(camelToSpace(lab))
				idx := strings.Index(low, ls)
				if idx < 0 {
					continue
				}
				rest := strings.TrimLeft(l.Text[idx+len(ls):], " :#-–\t")
				var raw string
				if _, ok := coerce(rest, f, opt); ok && rest != "" {
					raw = rest
				} else if r, ok := neighbourValue(p, li, f, opt); ok {
					raw = r
				} else {
					continue
				}
				sc := float64(len(ls)) / float64(len(low)+1)
				if best == nil || sc > best.score {
					best = &cand{raw, p.Number, sc}
				}
			}
		}
	}
	if best == nil {
		return "", 0, false
	}
	return best.raw, best.page, true
}

// neighbourValue looks right of, then below, line li for a value of the field's type.
func neighbourValue(p Page, li int, f *Field, opt ExtractOptions) (string, bool) {
	lb := p.Lines[li].BBox
	right, below := -1, -1
	for j, o := range p.Lines {
		if j == li {
			continue
		}
		ob := o.BBox
		sameRow := math.Min(ob.Y1, lb.Y1)-math.Max(ob.Y0, lb.Y0) > 0.5*math.Min(ob.H(), lb.H())
		if sameRow && ob.X0 >= lb.X1-2 && (right < 0 || ob.X0 < p.Lines[right].BBox.X0) {
			right = j
		}
		overlapX := math.Min(ob.X1, lb.X1)-math.Max(ob.X0, lb.X0) > 0
		if overlapX && ob.Y0 >= lb.Y1-2 && ob.Y0-lb.Y1 < 2*lb.H() && (below < 0 || ob.Y0 < p.Lines[below].BBox.Y0) {
			below = j
		}
	}
	for _, j := range []int{right, below} {
		if j >= 0 {
			if _, ok := coerce(p.Lines[j].Text, f, opt); ok {
				return p.Lines[j].Text, true
			}
		}
	}
	return "", false
}

func pickEntity(ents []Entity, f *Field) (Entity, bool) {
	want := map[string]string{"email": "email", "phone": "phone", "date": "date", "money": "money", "url": "url"}[f.Type]
	if want == "" {
		return Entity{}, false
	}
	var c []Entity
	for _, e := range ents {
		if e.Type == want {
			c = append(c, e)
		}
	}
	if len(c) == 0 {
		return Entity{}, false
	}
	if want == "money" && strings.Contains(strings.ToLower(f.Name), "total") {
		sort.SliceStable(c, func(i, j int) bool { return amount(c[i]) > amount(c[j]) })
		return c[0], true
	}
	if len(c) == 1 {
		return c[0], true
	}
	return Entity{}, false
}

func amount(e Entity) float64 {
	if m, ok := e.Normalized.(map[string]any); ok {
		v, _ := m["amount"].(float64)
		return v
	}
	return 0
}

// coerce converts raw text to the field's type.
func coerce(raw string, f *Field, opt ExtractOptions) (any, bool) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return nil, false
	}
	switch f.Type {
	case "number", "integer", "money", "float":
		var m string
		if f.Type == "money" {
			m = moneyRe.FindString(raw)
		}
		if m == "" {
			m = regexp.MustCompile(`-?\d[\d.,\s]*\d|-?\d`).FindString(raw)
		}
		if m == "" {
			return nil, false
		}
		v, _, ok := ParseMoney(m)
		if !ok {
			return nil, false
		}
		if f.Type == "integer" {
			return int64(math.Round(v)), true
		}
		return v, true
	case "date":
		for _, re := range []*regexp.Regexp{dateNumRe, dateTxtRe} {
			if m := re.FindString(raw); m != "" {
				if iso, ok := ParseDate(m, opt.DayFirst); ok {
					return iso, true
				}
			}
		}
		return nil, false
	case "email":
		m := emailRe.FindString(raw)
		return strings.ToLower(m), m != ""
	case "phone":
		m := phoneRe.FindString(raw)
		return strings.TrimSpace(m), m != ""
	case "url":
		m := urlRe.FindString(raw)
		return m, m != ""
	case "boolean", "bool":
		switch strings.ToLower(raw) {
		case "yes", "y", "true", "x", "☑", "✓", "✔":
			return true, true
		case "no", "n", "false", "☐":
			return false, true
		}
		return nil, false
	default:
		if f.re != nil {
			if m := f.re.FindStringSubmatch(raw); m != nil {
				if len(m) > 1 {
					return m[1], true
				}
				return m[0], true
			}
			return nil, false
		}
		return raw, true
	}
}

// fillArray maps the best-matching table onto an array-of-objects field.
func fillArray(d *Document, f *Field, opt ExtractOptions) ([]map[string]any, string) {
	tables := d.Tables()
	if len(tables) == 0 {
		return nil, ""
	}
	var keys []string
	for k := range f.Items {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	bestT, bestScore := -1, -1.0
	for ti, t := range tables {
		score := 0.0
		for _, k := range keys {
			for _, h := range t[0] {
				if labelScore(k, h) >= 0.5 {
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
	colFor := map[string]int{}
	used := map[int]bool{}
	for _, k := range keys {
		best, bs := -1, 0.49
		labels := []string{k}
		if f.Items[k] != nil {
			labels = f.Items[k].labels()
		}
		for c, h := range header {
			for _, l := range labels {
				if sc := labelScore(l, h); sc > bs && !used[c] {
					best, bs = c, sc
				}
			}
		}
		if best >= 0 {
			colFor[k] = best
			used[best] = true
		}
	}
	var rows []map[string]any
	if len(keys) == 0 { // untyped array: use header names
		for _, r := range t[1:] {
			obj := map[string]any{}
			for c, h := range header {
				if c < len(r) {
					obj[h] = r[c]
				}
			}
			rows = append(rows, obj)
		}
		return rows, strings.Join(header, " | ")
	}
	for _, r := range t[1:] {
		obj := map[string]any{}
		empty := true
		for _, k := range keys {
			c, ok := colFor[k]
			if !ok || c >= len(r) {
				obj[k] = nil
				continue
			}
			sub := f.Items[k]
			if sub == nil {
				sub = &Field{Type: "string"}
			}
			if v, ok := coerce(r[c], sub, opt); ok {
				obj[k] = v
				empty = false
			} else {
				obj[k] = nil
			}
		}
		if !empty {
			rows = append(rows, obj)
		}
	}
	return rows, strings.Join(header, " | ")
}
