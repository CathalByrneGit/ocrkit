package doc

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"unicode/utf8"
)

var numberedRe = regexp.MustCompile(`^\(?(\d{1,3})[.)]\s+`)
var bulletRe = regexp.MustCompile(`^\s*[•●▪◦‣■□➢►\-\*–·]\s+`)

// Markdown renders the document as GitHub-flavoured Markdown.
func (d *Document) Markdown() string {
	var sb strings.Builder
	for pi, p := range d.Pages {
		if len(d.Pages) > 1 {
			if pi > 0 {
				sb.WriteString("\n---\n\n")
			}
			fmt.Fprintf(&sb, "<!-- page %d -->\n\n", p.Number)
		}
		for _, b := range p.Blocks {
			switch b.Type {
			case Heading:
				sb.WriteString(strings.Repeat("#", b.Level) + " " + b.Text + "\n\n")
			case Paragraph:
				lines := strings.Split(b.Text, "\n")
				for i, l := range lines {
					lines[i] = mdEscape(l)
				}
				sb.WriteString(strings.Join(lines, "  \n") + "\n\n")
			case List:
				for _, it := range b.Items {
					if m := numberedRe.FindStringSubmatch(it); m != nil {
						sb.WriteString(m[1] + ". " + mdEscape(it[len(m[0]):]) + "\n")
					} else {
						sb.WriteString("- " + mdEscape(bulletRe.ReplaceAllString(it, "")) + "\n")
					}
				}
				sb.WriteString("\n")
			case Table:
				writeMDTable(&sb, b.Rows)
				sb.WriteString("\n")
			}
		}
	}
	return strings.TrimRight(sb.String(), "\n") + "\n"
}

var mdSpecial = regexp.MustCompile(`^(#{1,6}\s|>|[-+*]\s)`)
var mdNumber = regexp.MustCompile(`^(\d+)(\.\s)`)

// mdEscape keeps a paragraph from being read as a heading, quote or list.
func mdEscape(s string) string {
	if mdSpecial.MatchString(s) {
		return `\` + s
	}
	return mdNumber.ReplaceAllString(s, `${1}\${2}`)
}

func writeMDTable(sb *strings.Builder, rows [][]string) {
	if len(rows) == 0 {
		return
	}
	cols := 0
	for _, r := range rows {
		cols = max(cols, len(r))
	}
	cell := func(s string) string { return strings.ReplaceAll(s, "|", `\|`) }
	for i, r := range rows {
		sb.WriteString("|")
		for c := 0; c < cols; c++ {
			v := ""
			if c < len(r) {
				v = r[c]
			}
			sb.WriteString(" " + cell(v) + " |")
		}
		sb.WriteString("\n")
		if i == 0 {
			sb.WriteString("|" + strings.Repeat(" --- |", cols) + "\n")
		}
	}
}

// Text renders plain text, keeping tables column-aligned.
func (d *Document) Text() string {
	var sb strings.Builder
	for pi, p := range d.Pages {
		if pi > 0 {
			sb.WriteString("\f\n") // form feed between pages
		}
		for _, b := range p.Blocks {
			switch b.Type {
			case List:
				sb.WriteString(strings.Join(b.Items, "\n"))
			case Table:
				sb.WriteString(alignedTable(b.Rows))
			default:
				sb.WriteString(b.Text)
			}
			sb.WriteString("\n\n")
		}
	}
	return strings.TrimRight(sb.String(), "\n") + "\n"
}

func alignedTable(rows [][]string) string {
	var widths []int
	for _, r := range rows {
		for c, v := range r {
			if c >= len(widths) {
				widths = append(widths, 0)
			}
			widths[c] = max(widths[c], utf8.RuneCountInString(v))
		}
	}
	var lines []string
	for _, r := range rows {
		var parts []string
		for c, v := range r {
			parts = append(parts, v+strings.Repeat(" ", widths[c]-utf8.RuneCountInString(v)))
		}
		lines = append(lines, strings.TrimRight(strings.Join(parts, "   "), " "))
	}
	return strings.Join(lines, "\n")
}

// JSON renders the full structured result.
func (d *Document) JSON(indent bool) ([]byte, error) {
	if indent {
		return json.MarshalIndent(d, "", "  ")
	}
	return json.Marshal(d)
}

// Tables returns every table in the document.
func (d *Document) Tables() [][][]string {
	var out [][][]string
	for _, p := range d.Pages {
		for _, b := range p.Blocks {
			if b.Type == Table {
				out = append(out, b.Rows)
			}
		}
	}
	return out
}

// LineCount is the number of recognised lines across pages.
func (d *Document) LineCount() int {
	n := 0
	for _, p := range d.Pages {
		n += len(p.Lines)
	}
	return n
}
