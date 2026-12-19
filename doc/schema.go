package doc

import (
	"encoding/json"
	"fmt"
	"regexp"
	"sort"
	"strings"
)

// Field describes one value to extract. Objects nest through Props, arrays
// through Elem, to any depth.
type Field struct {
	Name        string
	Type        string // string, number, integer, money, date, email, phone, url, boolean, object, array
	Labels      []string
	Pattern     string
	Description string
	Props       []*Field // object: ordered sub-fields
	Elem        *Field   // array: element (object → table rows, scalar → list items)
	re          *regexp.Regexp
}

// Schema is an ordered set of fields.
type Schema struct {
	Fields []*Field
}

func (f *Field) labels() []string {
	return append([]string{camelToSpace(f.Name)}, f.Labels...)
}

// Leaves counts the scalar fields under f (f itself if scalar).
func (f *Field) Leaves() int {
	switch {
	case f.Type == "object":
		n := 0
		for _, p := range f.Props {
			n += p.Leaves()
		}
		return n
	case f.Elem != nil:
		return f.Elem.Leaves()
	}
	return 1
}

var typeNames = map[string]bool{
	"string": true, "number": true, "integer": true, "money": true, "date": true, "email": true,
	"phone": true, "url": true, "boolean": true, "object": true, "array": true, "table": true, "list": true,
}

// keywords that make a JSON object a field definition rather than a
// shorthand nested object ({"vendor": {"name": "string"}}).
var keywords = map[string]bool{
	"type": true, "properties": true, "items": true, "format": true, "description": true, "labels": true,
	"aliases": true, "x-labels": true, "pattern": true, "enum": true, "required": true, "title": true,
	"default": true, "$ref": true, "allOf": true, "anyOf": true, "oneOf": true, "examples": true,
	"minimum": true, "maximum": true, "minLength": true, "maxLength": true, "additionalProperties": true,
	"nullable": true, "const": true, "minItems": true, "maxItems": true, "$schema": true, "$defs": true,
	"definitions": true, "$id": true,
}

type schemaParser struct {
	defs  map[string]json.RawMessage
	depth int
}

// ParseSchema accepts, at any nesting depth:
//
//	{"invoice_number": "string", "vendor": {"name": "string", "iban": "string"}}
//	{"fields": {"total": {"type": "money", "labels": ["amount due"]}}}
//	JSON Schema: {"type": "object", "properties": {...}, "$defs": {...}} with $ref,
//	as Pydantic (model_json_schema) and Zod (zod-to-json-schema) emit.
func ParseSchema(data []byte) (*Schema, error) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(data, &root); err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}
	ps := &schemaParser{defs: map[string]json.RawMessage{}}
	for _, k := range []string{"$defs", "definitions"} {
		if raw, ok := root[k]; ok {
			var m map[string]json.RawMessage
			json.Unmarshal(raw, &m)
			for name, def := range m {
				ps.defs["#/"+k+"/"+name] = def
			}
		}
	}
	var fields []*Field
	var err error
	switch {
	case root["properties"] != nil:
		fields, err = ps.fieldMap(root["properties"])
	case root["fields"] != nil:
		fields, err = ps.fieldMap(root["fields"])
	case root["$ref"] != nil:
		f, ferr := ps.field("", data)
		fields, err = f.Props, ferr
	default:
		fields, err = ps.fieldMap(data)
	}
	if err != nil {
		return nil, err
	}
	return &Schema{Fields: fields}, nil
}

func (ps *schemaParser) fieldMap(data []byte) ([]*Field, error) {
	var m map[string]json.RawMessage
	if err := json.Unmarshal(data, &m); err != nil {
		return nil, fmt.Errorf("schema: %w", err)
	}
	var out []*Field
	for _, name := range jsonKeyOrder(data) {
		if keywords[name] && (name == "$schema" || name == "$defs" || name == "definitions" || name == "$id") {
			continue
		}
		f, err := ps.field(name, m[name])
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, nil
}

// isDefinition reports whether obj defines one field (rather than being a
// shorthand map of nested fields).
func isDefinition(m map[string]json.RawMessage) bool {
	for k := range m {
		if !keywords[k] {
			return false
		}
	}
	// {"title": "string", "description": "string"} is a shorthand object
	// whose fields happen to share keyword names.
	if m["type"] == nil && m["properties"] == nil && m["items"] == nil && m["$ref"] == nil &&
		m["anyOf"] == nil && m["oneOf"] == nil && m["allOf"] == nil {
		allTypes := len(m) > 0
		for _, v := range m {
			var s string
			if json.Unmarshal(v, &s) != nil || !typeNames[s] {
				allTypes = false
			}
		}
		return !allTypes
	}
	return true
}

func (ps *schemaParser) field(name string, raw json.RawMessage) (*Field, error) {
	ps.depth++
	defer func() { ps.depth-- }()
	if ps.depth > 32 {
		return nil, fmt.Errorf("schema field %s: nested too deeply (recursive $ref?)", name)
	}
	f := &Field{Name: name}
	var typ string
	if json.Unmarshal(raw, &typ) == nil {
		f.Type = normType(typ)
		if f.Type == "array" {
			f.Elem = nil // untyped: rows keyed by table headers
		}
		return f, nil
	}
	var m map[string]json.RawMessage
	if err := json.Unmarshal(raw, &m); err != nil {
		return nil, fmt.Errorf("schema field %s: %w", name, err)
	}
	if !isDefinition(m) {
		props, err := ps.fieldMap(raw)
		if err != nil {
			return nil, err
		}
		f.Type, f.Props = "object", props
		return f, nil
	}
	// $ref and anyOf/oneOf/allOf: take the referenced or first non-null schema,
	// keeping this level's labels and description.
	if ref := str(m["$ref"]); ref != "" {
		def, ok := ps.defs[ref]
		if !ok {
			return nil, fmt.Errorf("schema field %s: unknown $ref %q", name, ref)
		}
		base, err := ps.field(name, def)
		if err != nil {
			return nil, err
		}
		return ps.overlay(base, m)
	}
	for _, k := range []string{"anyOf", "oneOf", "allOf"} {
		if m[k] == nil {
			continue
		}
		var alts []json.RawMessage
		json.Unmarshal(m[k], &alts)
		for _, alt := range alts {
			var t map[string]json.RawMessage
			if json.Unmarshal(alt, &t) == nil && str(t["type"]) == "null" {
				continue
			}
			base, err := ps.field(name, alt)
			if err != nil {
				return nil, err
			}
			return ps.overlay(base, m)
		}
	}
	return ps.overlay(f, m)
}

// overlay applies a definition's own keywords on top of f.
func (ps *schemaParser) overlay(f *Field, m map[string]json.RawMessage) (*Field, error) {
	if t := m["type"]; t != nil {
		var s string
		var list []string
		if json.Unmarshal(t, &s) == nil {
			f.Type = normType(s)
		} else if json.Unmarshal(t, &list) == nil { // ["string", "null"]
			for _, x := range list {
				if x != "null" {
					f.Type = normType(x)
				}
			}
		}
	}
	switch str(m["format"]) {
	case "date", "date-time":
		f.Type = "date"
	case "email":
		f.Type = "email"
	case "uri", "url":
		f.Type = "url"
	case "phone":
		f.Type = "phone"
	case "money", "currency":
		f.Type = "money"
	}
	for _, k := range []string{"labels", "aliases", "x-labels"} {
		var l []string
		json.Unmarshal(m[k], &l)
		f.Labels = append(f.Labels, l...)
	}
	if t := str(m["title"]); t != "" && !strings.EqualFold(t, camelToSpace(f.Name)) && f.Name != "" {
		f.Labels = append(f.Labels, t)
	}
	if d := str(m["description"]); d != "" {
		f.Description = d
	}
	if p := str(m["pattern"]); p != "" {
		f.Pattern = p
		re, err := regexp.Compile(p)
		if err != nil {
			return nil, fmt.Errorf("schema field %s: bad pattern: %w", f.Name, err)
		}
		f.re = re
	}
	if props := m["properties"]; props != nil {
		sub, err := ps.fieldMap(props)
		if err != nil {
			return nil, err
		}
		f.Props = sub
		if f.Type == "" {
			f.Type = "object"
		}
	}
	if items := m["items"]; items != nil {
		elem, err := ps.elem(f.Name, items)
		if err != nil {
			return nil, err
		}
		f.Elem = elem
		if f.Type == "" {
			f.Type = "array"
		}
	}
	if f.Type == "" {
		f.Type = "string"
	}
	return f, nil
}

func (ps *schemaParser) elem(name string, raw json.RawMessage) (*Field, error) {
	return ps.field(name+"[]", raw)
}

func normType(t string) string {
	switch t {
	case "table", "list":
		return "array"
	case "float", "decimal":
		return "number"
	case "int":
		return "integer"
	case "bool":
		return "boolean"
	case "datetime", "date-time":
		return "date"
	}
	return t
}

func str(raw json.RawMessage) string {
	var s string
	json.Unmarshal(raw, &s)
	return s
}

// SourceFor returns the source of a flattened path: the path itself for a
// scalar ("bill_to.email"), the array's for a table cell ("lines[0].qty" →
// "lines").
func SourceFor(src map[string]FieldMatch, path string) (FieldMatch, string) {
	if m, ok := src[path]; ok {
		return m, path
	}
	if i := strings.IndexByte(path, '['); i > 0 {
		return src[path[:i]], path[:i]
	}
	return FieldMatch{}, ""
}

// FieldPaths lists the dotted paths of every field, depth first.
func (s *Schema) FieldPaths() []string {
	var out []string
	var walk func(prefix string, fs []*Field)
	walk = func(prefix string, fs []*Field) {
		for _, f := range fs {
			p := joinPath(prefix, f.Name)
			out = append(out, p)
			if f.Type == "object" {
				walk(p, f.Props)
			}
		}
	}
	walk("", s.Fields)
	return out
}

func joinPath(prefix, name string) string {
	if prefix == "" {
		return name
	}
	return prefix + "." + name
}

// Flatten turns nested values into dotted paths: {"a":{"b":1}} → a.b=1, and
// arrays of objects into a[0].b. emit is called in sorted order.
func Flatten(v any, prefix string, emit func(path string, v any)) {
	switch t := v.(type) {
	case map[string]any:
		keys := make([]string, 0, len(t))
		for k := range t {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			Flatten(t[k], joinPath(prefix, k), emit)
		}
	case []map[string]any:
		for i, r := range t {
			Flatten(r, fmt.Sprintf("%s[%d]", prefix, i), emit)
		}
	case []any:
		for i, r := range t {
			Flatten(r, fmt.Sprintf("%s[%d]", prefix, i), emit)
		}
	default:
		emit(prefix, v)
	}
}

// Paths lists the schema's fields as dotted paths in schema order, the way
// FlattenObjects names values: objects open into their fields, arrays stay
// whole ("bill_to.email", "lines").
func (s *Schema) Paths() []string {
	if s == nil {
		return nil
	}
	var out []string
	var walk func(fs []*Field, prefix string)
	walk = func(fs []*Field, prefix string) {
		for _, f := range fs {
			p := joinPath(prefix, f.Name)
			if f.Type == "object" {
				walk(f.Props, p)
				continue
			}
			out = append(out, p)
		}
	}
	walk(s.Fields, "")
	return out
}
