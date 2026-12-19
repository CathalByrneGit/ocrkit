package doc

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"fmt"
	"sort"
	"strings"
)

// CSV kinds.
const (
	CSVTables   = "tables"   // every detected table; multiple tables separated by a blank row
	CSVLines    = "lines"    // page,line,text,confidence,x0,y0,x1,y1
	CSVKV       = "kv"       // page,key,value
	CSVEntities = "entities" // page,type,text,normalized
	CSVFields   = "fields"   // field,value,method,raw,page,confidence,review (schema extraction); arrays flattened per row
	// CSVRecords is a batch kind: one row per document, one column per field.
	CSVRecords = "records"
)

// CSVKinds lists accepted kinds.
var CSVKinds = []string{CSVTables, CSVLines, CSVKV, CSVEntities, CSVFields}

// CSV renders part of the document/extraction as CSV. With kind "tables" and
// table >= 0 only that table (0-based) is written. If the document has no
// tables, "tables" falls back to "lines".
func CSV(d *Document, ex *Extraction, kind string, table int) ([]byte, error) {
	var buf bytes.Buffer
	w := csv.NewWriter(&buf)
	switch kind {
	case "", CSVTables:
		tables := d.Tables()
		if len(tables) == 0 {
			return CSV(d, ex, CSVLines, -1)
		}
		if table >= 0 {
			if table >= len(tables) {
				return nil, fmt.Errorf("table %d out of range (document has %d)", table, len(tables))
			}
			tables = tables[table : table+1]
		}
		for i, t := range tables {
			if i > 0 {
				w.Write([]string{})
			}
			w.WriteAll(padRows(t))
		}
	case CSVLines:
		w.Write([]string{"page", "line", "text", "confidence", "x0", "y0", "x1", "y1"})
		for _, p := range d.Pages {
			for i, l := range p.Lines {
				b := l.BBox
				w.Write([]string{itoa(p.Number), itoa(i + 1), l.Text, fmt.Sprintf("%.3f", l.Confidence),
					ftoa(b.X0), ftoa(b.Y0), ftoa(b.X1), ftoa(b.Y1)})
			}
		}
	case CSVKV:
		w.Write([]string{"page", "key", "value"})
		for _, kv := range ex.Pairs {
			w.Write([]string{itoa(kv.Page), kv.Key, kv.Value})
		}
	case CSVEntities:
		w.Write([]string{"page", "type", "text", "normalized"})
		for _, e := range ex.Entities {
			w.Write([]string{itoa(e.Page), e.Type, e.Text, jsonish(e.Normalized)})
		}
	case CSVFields:
		if ex.Fields == nil {
			return nil, fmt.Errorf("no schema fields: pass a schema to extract")
		}
		names := make([]string, 0, len(ex.Fields))
		for k := range ex.Fields {
			names = append(names, k)
		}
		sort.Strings(names)
		w.Write([]string{"field", "value", "method", "raw", "page", "confidence", "review"})
		for _, k := range names {
			v := ex.Fields[k]
			if rows, ok := v.([]map[string]any); ok {
				// arrays: one CSV row per item, columns field[i].key
				for i, r := range rows {
					keys := make([]string, 0, len(r))
					for kk := range r {
						keys = append(keys, kk)
					}
					sort.Strings(keys)
					for _, kk := range keys {
						w.Write([]string{fmt.Sprintf("%s[%d].%s", k, i, kk), jsonish(r[kk]), "table", "", "", "", ""})
					}
				}
				continue
			}
			src := ex.Sources[k]
			page, conf, review := "", "", ""
			if src.Page > 0 {
				page = fmt.Sprint(src.Page)
			}
			if src.Method != "" && src.Method != "missing" {
				conf = fmt.Sprintf("%.2f", src.Confidence)
			}
			if src.Review {
				review = "yes"
			}
			w.Write([]string{k, jsonish(v), src.Method, src.Raw, page, conf, review})
		}
	default:
		return nil, fmt.Errorf("unknown CSV kind %q (want one of %v)", kind, CSVKinds)
	}
	w.Flush()
	return buf.Bytes(), w.Error()
}

func padRows(t [][]string) [][]string {
	n := 0
	for _, r := range t {
		n = max(n, len(r))
	}
	out := make([][]string, len(t))
	for i, r := range t {
		out[i] = append(append([]string(nil), r...), make([]string, n-len(r))...)
	}
	return out
}

func itoa(i int) string     { return fmt.Sprint(i) }
func ftoa(f float64) string { return fmt.Sprintf("%.0f", f) }
func jsonish(v any) string {
	switch x := v.(type) {
	case nil:
		return ""
	case string:
		return x
	case float64:
		return fmt.Sprint(x)
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// Record is one document's extraction in a batch.
type Record struct {
	File       string                `json:"file"`
	Fields     map[string]any        `json:"fields"`
	Confidence map[string]float64    `json:"confidence,omitempty"`
	Review     []string              `json:"review,omitempty"` // fields to check
	Sources    map[string]FieldMatch `json:"sources,omitempty"`
}

// NewRecord summarises an extraction for batch output.
func NewRecord(file string, ex *Extraction) Record {
	r := Record{File: file, Fields: ex.Fields, Sources: ex.Sources, Confidence: map[string]float64{}}
	if r.Fields == nil {
		r.Fields = map[string]any{}
	}
	for k, m := range ex.Sources {
		if m.Method != "missing" {
			r.Confidence[k] = m.Confidence
		}
		if m.Review {
			r.Review = append(r.Review, k)
		}
	}
	sort.Strings(r.Review)
	return r
}

// RecordsCSV writes one row per document with a column per scalar field
// (arrays as JSON), plus min_confidence and review columns.
func RecordsCSV(recs []Record) ([]byte, error) {
	seen := map[string]bool{}
	var names []string
	for _, r := range recs {
		for k := range r.Fields {
			if !seen[k] {
				seen[k] = true
				names = append(names, k)
			}
		}
	}
	sort.Strings(names)
	var buf bytes.Buffer
	w := csv.NewWriter(&buf)
	w.Write(append(append([]string{"file"}, names...), "min_confidence", "review"))
	for _, r := range recs {
		row := []string{r.File}
		minConf := 1.0
		for _, k := range names {
			row = append(row, jsonish(r.Fields[k]))
			if c, ok := r.Confidence[k]; ok && c < minConf {
				minConf = c
			}
		}
		if len(r.Confidence) == 0 {
			minConf = 0
		}
		row = append(row, fmt.Sprintf("%.2f", minConf), strings.Join(r.Review, " "))
		w.Write(row)
	}
	w.Flush()
	return buf.Bytes(), w.Error()
}
