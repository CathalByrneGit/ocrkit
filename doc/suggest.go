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
	Items   []*SuggestedField `json:"items,omitempty"` // columns of an array field
}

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
	if _, ok := parseNumber(v); ok {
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
	for _, kv := range ex.Pairs {
		if wordCount(kv.Key) > 5 {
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
	for ti, t := range ex.Tables {
		if len(t) < 2 {
			continue
		}
		f := &SuggestedField{Name: "line_items", Type: "array"}
		if ti > 0 {
			f.Name = "table_" + string(rune('1'+ti))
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
			b.WriteString(", \"items\": {")
			writeFields(b, f.Items, indent+"  ")
			b.WriteString("\n" + indent + "}")
		}
		b.WriteByte('}')
	}
}
