package pleias

import (
	"fmt"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

// A port of Pleias-OCR's pleias_ocr/_vendor/markdown.py (to_md), with
// PARASPLIT and FILL off, as the engine uses it.

// mdSkip is SKIP: element types left out of the Markdown.
var mdSkip = map[string]bool{"header": true, "footer": true, "page_number": true, "image": true, "signature": true,
	"qr_code": true, "barcode": true, "separator": true, "stamp": true, "logo": true}

const openMax = 200

// lastSingleDollar is the index of the last "$" that is not part of a
// "$$" pair scanned from the right, or -1.
func lastSingleDollar(t string) int {
	i := strings.LastIndex(t, "$")
	for i > 0 && t[i-1] == '$' {
		i = strings.LastIndex(t[:i-1], "$")
	}
	return i
}

func oddDollars(t string) bool { return strings.Count(strings.ReplaceAll(t, "$$", ""), "$")%2 == 1 }

// balanceMath is balance_math: an unmatched single "$" is dropped.
func balanceMath(t string) string {
	if oddDollars(t) {
		if i := lastSingleDollar(t); i >= 0 {
			t = t[:i] + t[i+1:]
		}
	}
	return t
}

// closeElement is close_element: an open span at element end is closed
// when short, else its opener is dropped.
func closeElement(t string) string {
	if !oddDollars(t) {
		return t
	}
	i := lastSingleDollar(t)
	if i < 0 {
		return t
	}
	if utf8.RuneCountInString(t[i:]) <= openMax {
		return t + "$"
	}
	return t[:i] + t[i+1:]
}

func mdStr(v any) string {
	switch s := v.(type) {
	case string:
		return s
	case nil:
		return ""
	}
	return fmt.Sprint(v)
}

func truthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case string:
		return x != ""
	case float64:
		return x != 0
	case int:
		return x != 0
	}
	return true
}

func mdInt(v any) int {
	switch x := v.(type) {
	case int:
		return x
	case float64:
		return int(x)
	}
	return 0
}

func asMaps(v any) []map[string]any {
	var out []map[string]any
	switch xs := v.(type) {
	case []any:
		for _, x := range xs {
			if m, ok := x.(map[string]any); ok {
				out = append(out, m)
			}
		}
	case []map[string]any:
		out = xs
	}
	return out
}

var lowerStart = regexp.MustCompile(`^[a-zà-ÿ]`)

// joinLines is join_lines: line texts joined by spaces, a line-end hyphen
// joined to a lower-case continuation.
func joinLines(v any) string {
	ls := asMaps(v)
	cont := false
	for _, l := range ls {
		cont = cont || truthy(l["cont"])
	}
	out := ""
	for k, l := range ls {
		t := pyStrip(mdStr(l["text"]))
		nxt := k+1 < len(ls) && truthy(ls[k+1]["cont"])
		if !truthy(l["cont"]) && !nxt {
			t = balanceMath(t)
		}
		if t == "" {
			continue
		}
		switch {
		case strings.HasSuffix(out, "-") && lowerStart.MatchString(t):
			out = out[:len(out)-1] + t
		case out != "":
			out += " " + t
		default:
			out = t
		}
	}
	if cont {
		return closeElement(out)
	}
	return out
}

// htmlEscape is Python's html.escape with quote=True.
var htmlEscape = strings.NewReplacer("&", "&amp;", "<", "&lt;", ">", "&gt;", `"`, "&quot;", "'", "&#x27;").Replace

func spanAttrs(c map[string]any) string {
	sp := ""
	for _, k := range []string{"row_span", "col_span"} {
		if v := mdInt(c[k]); truthy(c[k]) && v > 1 {
			sp += fmt.Sprintf(` %s="%d"`, strings.ReplaceAll(k, "_", ""), v)
		}
	}
	return sp
}

func cellRows(cells []map[string]any) map[int][]map[string]any {
	rows := map[int][]map[string]any{}
	for _, c := range cells {
		r := mdInt(c["row"])
		rows[r] = append(rows[r], c)
	}
	for _, rc := range rows {
		sort.SliceStable(rc, func(a, b int) bool { return mdInt(rc[a]["col"]) < mdInt(rc[b]["col"]) })
	}
	return rows
}

// tableHTML is table_html, for tables without a full grid.
func tableHTML(e map[string]any) string {
	cells := asMaps(e["cells"])
	if len(cells) == 0 {
		return joinLines(e["lines"])
	}
	rows := cellRows(cells)
	var rs []int
	for r := range rows {
		rs = append(rs, r)
	}
	sort.Ints(rs)
	var b strings.Builder
	b.WriteString("<table>")
	for _, r := range rs {
		b.WriteString("<tr>")
		for _, c := range rows[r] {
			tag := "td"
			if truthy(c["is_header"]) {
				tag = "th"
			}
			fmt.Fprintf(&b, "<%s%s>%s</%s>", tag, spanAttrs(c), htmlEscape(mdStr(c["text"])), tag)
		}
		b.WriteString("</tr>")
	}
	b.WriteString("</table>")
	return b.String()
}

// tableHTMLv2 is table_html_v2: the full grid, header rows in <thead>.
func tableHTMLv2(e map[string]any) string {
	cells := asMaps(e["cells"])
	if len(cells) == 0 {
		return joinLines(e["lines"])
	}
	h := mdInt(e["header_rows"])
	nr := mdInt(e["n_rows"])
	if nr == 0 {
		for _, c := range cells {
			nr = max(nr, mdInt(c["row"]))
		}
		nr++
	}
	rows := cellRows(cells)
	tr := func(r int) string {
		var b strings.Builder
		b.WriteString("<tr>")
		for _, c := range rows[r] {
			tag := "td"
			if r < h {
				tag = "th"
			}
			var parts []string
			for _, x := range strings.Split(mdStr(c["text"]), "\n") {
				if x = pyStrip(x); x != "" {
					parts = append(parts, htmlEscape(x))
				}
			}
			fmt.Fprintf(&b, "<%s%s>%s</%s>", tag, spanAttrs(c), strings.Join(parts, "<br>"), tag)
		}
		b.WriteString("</tr>")
		return b.String()
	}
	var head, body strings.Builder
	for r := 0; r < min(h, nr); r++ {
		head.WriteString(tr(r))
	}
	for r := h; r < nr; r++ {
		body.WriteString(tr(r))
	}
	out := "<table>"
	if head.Len() > 0 {
		out += "<thead>" + head.String() + "</thead>"
	}
	return out + "<tbody>" + body.String() + "</tbody></table>"
}

var dollarEnds = regexp.MustCompile(`^\s*\$\$|\$\$\s*$`)

// Markdown is Pleias's to_md: elements (in Pleias's JSON form) as
// Markdown. Page furniture (header, footer, page number) is included only
// when furniture is true; non-text regions never are.
func Markdown(elements []map[string]any, furniture bool) string {
	var parts []string
	for _, e := range elements {
		t := mdStr(e["type"])
		if mdSkip[t] && !(furniture && (t == "header" || t == "footer" || t == "page_number")) {
			continue
		}
		if t == "table" {
			if _, ok := e["grid_ok"]; ok {
				parts = append(parts, tableHTMLv2(e))
			} else {
				parts = append(parts, tableHTML(e))
			}
			continue
		}
		if t == "equation" {
			for _, l := range asMaps(e["lines"]) {
				if mdStr(l["src"]) != "fr" {
					t = "paragraph"
					break
				}
			}
		}
		if t == "equation" {
			src := joinLines(e["lines"])
			if src == "" {
				src = mdStr(e["text"])
			}
			if tex := pyStrip(dollarEnds.ReplaceAllString(src, "")); tex != "" {
				parts = append(parts, "$$\n"+tex+"\n$$")
			}
			continue
		}
		txt := joinLines(e["lines"])
		if txt == "" {
			txt = balanceMath(pyStrip(strings.ReplaceAll(mdStr(e["text"]), "\n", " ")))
		}
		if txt == "" {
			continue
		}
		switch t {
		case "title":
			txt = "# " + txt
		case "heading":
			txt = "## " + txt
		}
		parts = append(parts, txt)
	}
	return strings.Join(parts, "\n\n") + "\n"
}
