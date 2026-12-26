package myna

import (
	"html"
	"image"
	"image/color"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/doc"
)

// asHTML writes a document page the way myna-ocr writes HTML, without the
// spans' order mattering to anything but the table cells.
func asHTML(p doc.Page) string {
	var out []string
	for _, b := range p.Blocks {
		switch b.Type {
		case doc.Heading:
			out = append(out, "<h"+itoa(b.Level)+">"+escapeHTML.Replace(b.Text)+"</h"+itoa(b.Level)+">")
		case doc.List:
			out = append(out, "<ul>")
			for _, it := range b.Items {
				out = append(out, "<li>"+escapeHTML.Replace(it)+"</li>")
			}
			out = append(out, "</ul>")
		case doc.Table:
			out = append(out, "<table>")
			for r := range b.Rows {
				row := "<tr>"
				for _, c := range b.Cells {
					if c.Row != r {
						continue
					}
					tag := "td"
					if c.Header {
						tag = "th"
					}
					row += "<" + tag
					if c.RowSpan > 1 {
						row += ` rowspan="` + itoa(c.RowSpan) + `"`
					}
					if c.ColSpan > 1 {
						row += ` colspan="` + itoa(c.ColSpan) + `"`
					}
					row += ">" + htmlText.Replace(c.Text) + "</" + tag + ">"
				}
				out = append(out, row+"</tr>")
			}
			out = append(out, "</table>")
		default:
			out = append(out, "<p>"+escapeHTML.Replace(b.Text)+"</p>")
		}
	}
	return strings.Join(out, "\n")
}

// The document holds what myna-ocr's HTML holds.
func TestDocumentHoldsThePage(t *testing.T) {
	dir := os.Getenv("OCRKIT_MYNA_MODELS")
	if dir == "" {
		t.Skip("set OCRKIT_MYNA_MODELS to run")
	}
	e, err := Open(dir)
	if err != nil {
		t.Fatal(err)
	}
	for _, file := range []string{"testdata/upright_pages.json", "testdata/math_pages.json"} {
		var ref []struct{ Page, HTML string }
		load(t, file, &ref)
		for _, r := range ref {
			g := readGray(t, "../../"+r.Page)
			p, err := e.Read(g)
			if err != nil {
				t.Fatal(err)
			}
			want := strings.ReplaceAll(r.HTML, "<br>", " ")
			if got := asHTML(p); html.UnescapeString(got) != html.UnescapeString(want) {
				t.Errorf("%s:\n%s\nwant:\n%s", r.Page, got, want)
			}
			if p.Width != g.Rect.Dx() || p.Height != g.Rect.Dy() {
				t.Errorf("%s: page %dx%d", r.Page, p.Width, p.Height)
			}
			for _, b := range p.Blocks {
				if len(b.Lines) == 0 || slices.ContainsFunc(b.Lines, func(i int) bool { return i < 0 || i >= len(p.Lines) }) {
					t.Errorf("%s: block %q has lines %v of %d", r.Page, b.Text, b.Lines, len(p.Lines))
				}
			}
		}
	}
}

func TestTableCellsFromHTML(t *testing.T) {
	rows, cells, heads := gridOf("<table>\n<tr><th rowspan=\"2\">A &amp; B</th><th colspan=\"2\">C</th></tr>\n<tr><td>d<br>e</td><td></td></tr>\n</table>")
	want := [][]string{{"A & B", "C", ""}, {"", "d e", ""}}
	if !slices.EqualFunc(rows, want, slices.Equal) || heads != 1 {
		t.Fatalf("%q, %d head rows", rows, heads)
	}
	var at [][4]int
	for _, c := range cells {
		at = append(at, [4]int{c.Row, c.Col, c.RowSpan, c.ColSpan})
	}
	if !slices.Equal(at, [][4]int{{0, 0, 2, 1}, {0, 1, 1, 2}, {1, 1, 1, 1}, {1, 2, 1, 1}}) {
		t.Fatal(at)
	}
}

func TestTransparencyIsWhite(t *testing.T) {
	img := image.NewNRGBA(image.Rect(0, 0, 2, 1))
	img.SetNRGBA(1, 0, color.NRGBA{A: 255})
	if g := gray(img); g.Pix[0] != 255 || g.Pix[1] != 0 {
		t.Fatal(g.Pix)
	}
}
