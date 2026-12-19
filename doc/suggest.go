package doc

import (
	"bytes"
	"encoding/json"
	"regexp"
	"strings"
)

// SuggestedField is one field of a suggested schema.
type SuggestedField struct {
	Name    string            `json:"name"`
	Type    string            `json:"type"`
	Labels  []string          `json:"labels,omitempty"`
	Example string            `json:"example,omitempty"`
	Items   []*SuggestedField `json:"items,omitempty"`      // columns of an array field
	Props   []*SuggestedField `json:"properties,omitempty"` // fields of a nested object
}

var numberOnly = regexp.MustCompile(`^[-+]?\d[\d.,\s]*%?$`)

var nonIdent = regexp.MustCompile(`[^a-z0-9]+`)

func snake(s string) string {
	s = strings.Trim(nonIdent.ReplaceAllString(strings.ToLower(s), "_"), "_")
	if s == "" {
		return "field"
	}
	if s[0] >= '0' && s[0] <= '9' {
		s = "f_" + s
	}
	return s
}

// inferType guesses a schema type from an example value.
func inferType(v string, dayFirst bool) string {
	v = strings.TrimSpace(v)
	switch {
	case emailRe.MatchString(v) && len(emailRe.FindString(v)) >= len(v)-1:
		return "email"
	case urlRe.MatchString(v) && len(urlRe.FindString(v)) >= len(v)-1:
		return "url"
	}
	if _, ok := ParseDate(v, dayFirst); ok {
		return "date"
	}
	if moneyRe.MatchString(v) && len(moneyRe.FindString(v)) >= len(v)-2 {
		return "money"
	}
	if phoneRe.MatchString(v) && len(phoneRe.FindString(v)) >= len(v)-1 && strings.Count(v, " ")+strings.Count(v, "-") > 1 {
		return "phone"
	}
	if _, ok := parseNumber(v); ok && numberOnly.MatchString(v) {
		if strings.ContainsAny(v, ".,") {
			return "number"
		}
		return "integer"
	}
	if phoneRe.MatchString(v) && len(phoneRe.FindString(v)) >= len(v)-1 && strings.Count(v, " ")+strings.Count(v, "-") > 0 {
		return "phone"
	}
	return "string"
}

// SuggestSchema proposes a schema from a sample document's key/value pairs
// and tables, for the user to edit, as in "suggest from samples".
func SuggestSchema(d *Document, ex *Extraction, dayFirst bool) []*SuggestedField {
	var out []*SuggestedField
	seen := map[string]bool{}
	add := func(f *SuggestedField) {
		base, n := f.Name, 2
		for seen[f.Name] {
			f.Name = base + "_" + string(rune('0'+n))
			n++
		}
		seen[f.Name] = true
		out = append(out, f)
	}
	// Sections ("Bill To:" over a name, address and email) become nested
	// objects; their lines are not offered again as top-level fields.
	inSection, secSeen := map[string]bool{}, map[string]bool{}
	var sections []*SuggestedField
	for _, p := range d.Pages {
		for _, l := range p.Lines {
			head := strings.TrimSpace(l.Text)
			if !isSectionHead(head) || secSeen[snake(head)] {
				continue
			}
			label := strings.TrimSpace(strings.TrimSuffix(head, ":"))
			sc, ok := findSection(d, []string{label}, ExtractOptions{DayFirst: dayFirst})
			if !ok {
				continue
			}
			obj := &SuggestedField{Name: snake(label), Type: "object", Labels: []string{label}}
			sub := map[string]bool{}
			prop := func(name, typ, example string) {
				if !sub[name] {
					sub[name] = true
					obj.Props = append(obj.Props, &SuggestedField{Name: name, Type: typ, Example: example})
				}
			}
			var plain []string
			for _, sl := range sc.lines {
				t := strings.TrimSpace(sl.Text)
				inSection[norm(t)] = true
				if m := kvSplit.FindStringSubmatch(t); m != nil && wordCount(m[1]) <= 4 {
					prop(snake(m[1]), inferType(m[2], dayFirst), m[2])
					continue
				}
				switch typ := inferType(t, dayFirst); typ {
				case "email", "phone", "url":
					prop(typ, typ, t)
				case "string":
					plain = append(plain, t)
				}
			}
			var named []*SuggestedField
			if len(plain) > 0 {
				named = append(named, &SuggestedField{Name: "name", Type: "string", Example: plain[0]})
			}
			if len(plain) > 1 {
				named = append(named, &SuggestedField{Name: "address", Type: "string", Example: strings.Join(plain[1:], ", ")})
			}
			var first []*SuggestedField
			for _, n := range named {
				if !sub[n.Name] {
					first = append(first, n)
				}
			}
			obj.Props = append(first, obj.Props...)
			if len(obj.Props) > 0 {
				secSeen[obj.Name] = true
				sections = append(sections, obj)
			}
		}
	}
	for _, kv := range ex.Pairs {
		if wordCount(kv.Key) > 5 || inSection[norm(kv.Key+": "+kv.Value)] || inSection[norm(kv.Value)] {
			continue
		}
		name := snake(kv.Key)
		// "Invoice No" → invoice_number reads better and matches more labels.
		name = strings.TrimSuffix(strings.TrimSuffix(name, "_no"), "_nr")
		if name != snake(kv.Key) {
			name += "_number"
		}
		add(&SuggestedField{Name: name, Type: inferType(kv.Value, dayFirst), Labels: []string{kv.Key}, Example: kv.Value})
	}
	for _, f := range sections {
		add(f)
	}
	nt := 0
	for _, t := range ex.Tables {
		if len(t) < 2 || sectionPanel(t[0]) || kvGrid(t[0]) {
			continue
		}
		f := &SuggestedField{Name: "line_items", Type: "array"}
		if nt++; nt > 1 {
			f.Name = "table_" + string(rune('0'+nt))
		}
		for c, h := range t[0] {
			ex := ""
			if c < len(t[1]) {
				ex = t[1][c]
			}
			f.Items = append(f.Items, &SuggestedField{Name: snake(h), Type: inferType(ex, dayFirst), Labels: []string{h}, Example: ex})
		}
		add(f)
	}
	return out
}

// SchemaJSON renders suggested fields in the {"fields": {...}} schema format,
// keeping field order.
func SchemaJSON(fields []*SuggestedField) []byte {
	var b bytes.Buffer
	b.WriteString("{\n  \"fields\": {")
	writeFields(&b, fields, "    ")
	b.WriteString("\n  }\n}\n")
	return b.Bytes()
}

func writeFields(b *bytes.Buffer, fields []*SuggestedField, indent string) {
	for i, f := range fields {
		if i > 0 {
			b.WriteByte(',')
		}
		name, _ := json.Marshal(f.Name)
		b.WriteString("\n" + indent)
		b.Write(name)
		b.WriteString(": {\"type\": ")
		t, _ := json.Marshal(f.Type)
		b.Write(t)
		if len(f.Labels) > 0 {
			l, _ := json.Marshal(f.Labels)
			b.WriteString(", \"labels\": ")
			b.Write(l)
		}
		if len(f.Items) > 0 {
			b.WriteString(", \"items\": {\"type\": \"object\", \"properties\": {")
			writeFields(b, f.Items, indent+"  ")
			b.WriteString("\n" + indent + "}}")
		}
		if len(f.Props) > 0 {
			b.WriteString(", \"properties\": {")
			writeFields(b, f.Props, indent+"  ")
			b.WriteString("\n" + indent + "}")
		}
		b.WriteByte('}')
	}
}

// sectionPanel: a "table" that is really side-by-side sections.
func sectionPanel(header []string) bool {
	for _, h := range header {
		if h != "" && !isSectionHead(h) {
			return false
		}
	}
	return true
}

// kvGrid: a header with "Key: value" cells is a key/value layout, whose
// pairs are already suggested, not a data table.
func kvGrid(header []string) bool {
	for _, h := range header {
		if kvSplit.MatchString(h) {
			return true
		}
	}
	return false
}
