package tui

import (
	"fmt"
	"path/filepath"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	onnx "github.com/ocrkit/goonnx"
	"go.kenn.io/kit/tui/helplayout"
	"go.kenn.io/kit/tui/helprender"
	"go.kenn.io/kit/tui/markdownrender"
	"go.kenn.io/kit/tui/screen"
	"go.kenn.io/kit/tui/splitlayout"
	"go.kenn.io/kit/tui/termtext"

	"github.com/ocrkit/ocrkit/doc"
	"github.com/ocrkit/ocrkit/hub"
	"github.com/ocrkit/ocrkit/models"
)

var layoutCfg = splitlayout.Config{ListMinWidth: 28, ListMaxWidth: 44, DetailReservedWidth: 90, DetailMinWidth: 40, MinBodyHeight: 5}

func (m *model) View() tea.View {
	v := tea.NewView(m.render())
	v.AltScreen = true
	v.WindowTitle = "ocrkit"
	return v
}

func (m *model) render() string {
	if m.w == 0 {
		return ""
	}
	footer := m.footer()
	footerLines := strings.Count(footer, "\n") + 1
	g := layoutCfg.Geometry(m.w, m.h, footerLines)

	var body string
	listTitle, list, detailTitle, detail := m.panes(g)
	if splitlayout.PickLayout(m.w, m.h) == splitlayout.Split {
		lp := m.pane(listTitle, list, g.ListOuterW, g.BodyH, m.focusList)
		dp := m.pane(detailTitle, detail, m.w-g.ListOuterW, g.BodyH, !m.focusList)
		body = lipgloss.JoinHorizontal(lipgloss.Top, lp, dp)
	} else if m.focusList {
		body = m.pane(listTitle, list, m.w, g.BodyH, true)
	} else {
		body = m.pane(detailTitle, detail, m.w, g.BodyH, true)
	}
	out := lipgloss.JoinVertical(lipgloss.Left, m.titleBar(), body, m.infoBar(), footer)
	if m.modal != modalNone {
		out = screen.OverlayCentered(out, m.modalView(), m.w, m.h)
	}
	return out
}

// inner sizes for a pane of the given outer size (border on every side).
func innerSize(outerW, outerH int) (int, int) { return max(1, outerW-2), max(1, outerH-2) }

func (m *model) pane(title string, lines []string, outerW, outerH int, focused bool) string {
	border := m.th.border
	if focused {
		border = m.th.borderFocus
	}
	iw, ih := innerSize(outerW, outerH)
	if len(lines) > ih {
		lines = lines[:ih]
	}
	for i, l := range lines {
		lines[i] = screen.Truncate(l, iw)
	}
	box := splitlayout.PaneStyle(border, outerW, outerH).Render(strings.Join(lines, "\n"))
	if title == "" {
		return box
	}
	// Write the title into the top border.
	t := " " + termtext.Truncate(title, max(1, iw-4), "…") + " "
	st := m.th.bold(m.th.muted)
	if focused {
		st = m.th.bold(m.th.action)
	}
	rows := strings.SplitN(box, "\n", 2)
	rows[0] = screen.Splice(rows[0], st.Render(t), 2, screen.Width(t))
	return strings.Join(rows, "\n")
}

func (m *model) titleBar() string {
	parts := []string{m.th.bold(m.th.action).Render(" ◆ ocrkit ")}
	for i, n := range screenNames {
		label := fmt.Sprintf("%d %s", i+1, n)
		if screenID(i) == m.screen {
			parts = append(parts, m.th.tabOn().Render(label))
		} else {
			parts = append(parts, m.th.tabOff().Render(label))
		}
	}
	left := strings.Join(parts, " ")
	right := m.th.fg(m.th.muted).Render(fmt.Sprintf("lang %s · goonnx %s · %s ", m.lang(), onnx.Version, onnx.SIMD()))
	gap := m.w - screen.Width(left) - screen.Width(right)
	if gap < 1 {
		return screen.Truncate(left, m.w)
	}
	return left + strings.Repeat(" ", gap) + right
}

func (m *model) infoBar() string {
	var s string
	switch {
	case m.busy != "":
		s = m.th.fg(m.th.action).Render(m.spin.View()+" ") + m.th.fg(m.th.secondary).Render(m.busy+m.progress())
	case m.errMsg != "":
		s = m.th.bold(m.th.danger).Render("✗ ") + m.th.fg(m.th.danger).Render(termtext.SanitizeLine(m.errMsg))
	case m.status != "":
		s = m.th.fg(m.th.success).Render("✓ ") + m.th.fg(m.th.secondary).Render(termtext.SanitizeLine(m.status))
	}
	return screen.Truncate(" "+s, m.w)
}

func (m *model) progress() string {
	for _, d := range m.docs {
		if d.status == stRunning && d.pages > 1 {
			return fmt.Sprintf(" — page %d/%d", d.page, d.pages)
		}
	}
	return ""
}

func (m *model) footer() string {
	k := func(key, desc string) helplayout.HelpItem { return helplayout.HelpItem{Key: key, Description: desc} }
	nav := []helplayout.HelpItem{k("1-3", "screens"), k("tab", "focus"), k("j/k", "move"), k("L", "language"), k("q", "quit")}
	var act []helplayout.HelpItem
	switch m.screen {
	case scrDocs:
		act = []helplayout.HelpItem{k("o", "open"), k("[ ]", "format"), k("v", "csv kind"), k("r", "raw"), k("s", "save"), k("y", "copy"), k("S", "schema"), k("R", "re-run"), k("x", "remove")}
	case scrModels:
		act = []helplayout.HelpItem{k("enter", "download"), k("u", "use language")}
	case scrHub:
		act = []helplayout.HelpItem{k("/", "search"), k("i", "install")}
	}
	rows := helplayout.ReflowRows([][]helplayout.HelpItem{act, nav}, m.w-1, helprender.ColumnGap)
	return helprender.RenderHelpTable(rows, helprender.Styles{
		Key: m.th.bold(m.th.action), Description: m.th.fg(m.th.muted), BorderColor: m.th.border,
	})
}

// panes returns the titles and content lines of the list and detail panes.
func (m *model) panes(g splitlayout.Geom) (string, []string, string, []string) {
	listW, listH := g.ListInnerW, g.ListInnerH
	detW, detH := g.DetailInnerW, g.DetailInnerH
	if splitlayout.PickLayout(m.w, m.h) != splitlayout.Split {
		listW, listH = innerSize(m.w, g.BodyH)
		detW, detH = listW, listH
	}
	switch m.screen {
	case scrModels:
		return "Language packs", m.modelList(listW, listH), "Details", m.modelDetail(detW)
	case scrHub:
		t := "Results"
		if m.query != "" {
			t = fmt.Sprintf("Results for %q", m.query)
		}
		return t, m.hubList(listW, listH), "Repository", m.hubDetail(detW)
	}
	return fmt.Sprintf("Documents (%d)", len(m.docs)), m.docList(listW, listH), m.docTitle(), m.docDetail(detW, detH)
}

// selectable renders a list row; the selected row gets a marker and colour.
func (m *model) row(sel bool, main, meta string, w int) string {
	mark := "  "
	st := m.th.fg(m.th.text)
	if sel {
		mark = m.th.bold(m.th.action).Render("▌ ")
		st = m.th.bold(m.th.action)
	}
	main = st.Render(main)
	if meta == "" {
		return mark + main
	}
	gap := w - 2 - screen.Width(main) - screen.Width(meta)
	if gap < 1 {
		return mark + main
	}
	return mark + main + strings.Repeat(" ", gap) + m.th.fg(m.th.muted).Render(meta)
}

// window keeps sel visible in a list of n rows with height h.
func window(sel, n, h int) (int, int) {
	start := max(0, min(sel-h/2, n-h))
	return start, min(n, start+h)
}

// ---------- documents ----------

func (m *model) docList(w, h int) []string {
	if len(m.docs) == 0 {
		return []string{"", m.th.fg(m.th.muted).Render("  No documents yet."), "", "  Press " + m.th.bold(m.th.action).Render("o") + " to open an image or PDF."}
	}
	var out []string
	a, b := window(m.docSel, len(m.docs), h)
	for i := a; i < b; i++ {
		d := m.docs[i]
		var meta string
		switch d.status {
		case stQueued:
			meta = "queued"
		case stRunning:
			meta = m.spin.View()
		case stFailed:
			meta = m.th.fg(m.th.danger).Render("failed")
		case stDone:
			meta = fmt.Sprintf("%dp %dl", len(d.res.Document.Pages), d.res.Document.LineCount())
		}
		name := termtext.Truncate(termtext.SanitizeLine(filepath.Base(d.path)), max(4, w-12), "…")
		out = append(out, m.row(i == m.docSel, name, meta, w))
	}
	return out
}

func (m *model) docTitle() string {
	d := m.current()
	if d == nil {
		return "Output"
	}
	return termtext.SanitizeLine(filepath.Base(d.path))
}

func (m *model) formatTabs() string {
	var parts []string
	for i, f := range formats {
		label := f.name
		if i == 4 {
			label += ":" + doc.CSVKinds[m.csvKind]
		}
		if i == m.format {
			parts = append(parts, m.th.tabOn().Render(label))
		} else {
			parts = append(parts, m.th.tabOff().Render(label))
		}
	}
	mode := ""
	if m.format == 0 && m.raw {
		mode = m.th.fg(m.th.warning).Render(" raw")
	}
	return strings.Join(parts, "") + mode
}

func (m *model) docDetail(w, h int) []string {
	d := m.current()
	head := []string{m.formatTabs(), m.th.fg(m.th.border).Render(strings.Repeat("─", w))}
	if d == nil {
		return append(head, "", m.th.fg(m.th.muted).Render(" Open a document to see Markdown, text, JSON, extracted fields and CSV."))
	}
	switch d.status {
	case stQueued, stRunning:
		return append(head, "", m.th.fg(m.th.secondary).Render(" "+m.spin.View()+" running OCR…"))
	case stFailed:
		return append(head, "", m.th.fg(m.th.danger).Render(" "+termtext.SanitizeLine(d.err.Error())))
	}
	info := m.th.fg(m.th.muted).Render(fmt.Sprintf(" %d page(s) · %d lines · %v · schema %s",
		len(d.res.Document.Pages), d.res.Document.LineCount(), d.res.Elapsed.Round(1e6), orDash(filepath.Base(m.schemaPath))))
	head = append(head, info)

	m.view.SetWidth(w - 1)
	m.view.SetHeight(max(1, h-len(head)))
	key := fmt.Sprintf("%p|%d|%d|%v|%d|%v", d, m.format, m.csvKind, m.raw, w, m.dark)
	if key != m.viewKey {
		m.viewKey = key
		m.view.SetContentLines(m.contentLines(d, w-1))
		m.view.GotoTop()
	}
	lines := head
	for _, l := range strings.Split(m.view.View(), "\n") {
		lines = append(lines, " "+l)
	}
	if pct := m.view.ScrollPercent(); m.view.TotalLineCount() > m.view.Height() {
		lines[0] += m.th.fg(m.th.muted).Render(fmt.Sprintf("  %3.0f%%", pct*100))
	}
	return lines
}

func (m *model) contentLines(d *docEntry, w int) []string {
	text := m.output(d)
	if m.format == 0 && !m.raw {
		bg := m.th.codeBG
		if lines, err := markdownrender.RenderLines(text, markdownrender.Options{Width: w - 1, CodeBlockBackground: &bg}); err == nil {
			return lines
		}
	}
	var out []string
	for _, l := range strings.Split(termtext.SanitizeBlock(text), "\n") {
		out = append(out, termtext.Wrap(l, max(10, w-1))...)
	}
	return out
}

func orDash(s string) string {
	if s == "" || s == "." {
		return "—"
	}
	return s
}

// ---------- models ----------

func (m *model) modelList(w, h int) []string {
	packs := models.Packs()
	var out []string
	a, b := window(m.modelSel, len(packs), h)
	for i := a; i < b; i++ {
		p := packs[i]
		ok, _ := m.store.PackStatus(p.Name)
		meta := fmt.Sprintf("%.0f MB", p.SizeMB())
		if ok {
			meta = m.th.fg(m.th.success).Render("✓ ") + meta
		}
		name := p.Name
		if i == m.langIdx {
			name += " ●"
		}
		out = append(out, m.row(i == m.modelSel, name, meta, w))
	}
	return out
}

func (m *model) modelDetail(w int) []string {
	p := models.Packs()[m.modelSel]
	ok, where := m.store.PackStatus(p.Name)
	state := m.th.fg(m.th.warning).Render("not downloaded — press enter")
	if ok {
		state = m.th.fg(m.th.success).Render("ready") + m.th.fg(m.th.muted).Render(" ("+where+")")
	}
	lbl := m.th.fg(m.th.muted)
	out := []string{
		m.th.bold(m.th.text).Render(" " + p.Name),
		"",
		lbl.Render(" status    ") + state,
		lbl.Render(" size      ") + fmt.Sprintf("%.1f MB recognizer + shared detector", p.SizeMB()),
	}
	for _, r := range p.Files() {
		out = append(out, lbl.Render(" file      ")+m.link(r.String(), hub.RepoURL(r.Repo)+"/blob/"+orMain(r.Rev)+"/"+r.Path))
	}
	out = append(out, "", m.th.bold(m.th.text).Render(" Installed from Hugging Face"))
	inst := m.store.List()
	if len(inst) == 0 {
		out = append(out, lbl.Render(" none yet — search on screen 3 and press i"))
	}
	for _, in := range inst {
		ok := 0
		for _, c := range in.Models {
			if c.Compatible {
				ok++
			}
		}
		out = append(out, " "+m.link(in.Repo, hub.RepoURL(in.Repo))+lbl.Render(fmt.Sprintf("  %d files · %d/%d models run on goonnx", len(in.Files), ok, len(in.Models))))
	}
	return out
}

func orMain(rev string) string {
	if rev == "" {
		return "main"
	}
	return rev
}

// link renders text as an OSC 8 hyperlink, so terminals that support it make
// it clickable.
func (m *model) link(text, url string) string {
	return lipgloss.NewStyle().Foreground(m.th.action).Underline(true).Hyperlink(url).Render(text)
}

// ---------- hub ----------

func (m *model) hubList(w, h int) []string {
	if len(m.hits) == 0 {
		return []string{"", m.th.fg(m.th.muted).Render("  Press / to search ONNX models"), m.th.fg(m.th.muted).Render("  on Hugging Face.")}
	}
	var out []string
	a, b := window(m.hitSel, len(m.hits), h)
	for i := a; i < b; i++ {
		hit := m.hits[i]
		name := termtext.Truncate(termtext.SanitizeLine(hit.ID), max(4, w-10), "…")
		out = append(out, m.row(i == m.hitSel, name, "↓"+short(hit.Downloads), w))
	}
	return out
}

func short(n int) string {
	switch {
	case n >= 1e6:
		return fmt.Sprintf("%.1fM", float64(n)/1e6)
	case n >= 1e3:
		return fmt.Sprintf("%.1fk", float64(n)/1e3)
	}
	return fmt.Sprint(n)
}

func (m *model) hubDetail(w int) []string {
	if len(m.hits) == 0 {
		return nil
	}
	hit := m.hits[m.hitSel]
	lbl := m.th.fg(m.th.muted)
	out := []string{
		" " + m.th.bold(m.th.text).Render(termtext.SanitizeLine(hit.ID)),
		" " + m.link(hit.URL, hit.URL),
		"",
		lbl.Render(" downloads ") + fmt.Sprint(hit.Downloads) + lbl.Render("   likes ") + fmt.Sprint(hit.Likes),
		lbl.Render(" task      ") + orDash(hit.PipelineTag),
		lbl.Render(" updated   ") + hit.LastMod.Format("2006-01-02"),
	}
	if len(hit.Tags) > 0 {
		tags := termtext.SanitizeLine(strings.Join(hit.Tags, " · "))
		for i, l := range termtext.Wrap(tags, max(10, w-12)) {
			p := "           "
			if i == 0 {
				p = " tags      "
			}
			out = append(out, lbl.Render(p)+m.th.fg(m.th.purple).Render(l))
		}
	}
	out = append(out, "", m.th.bold(m.th.text).Render(" Files"))
	if e, ok := m.filesErr[hit.ID]; ok {
		return append(out, m.th.fg(m.th.danger).Render(" "+termtext.SanitizeLine(e)))
	}
	files, ok := m.files[hit.ID]
	if !ok {
		return append(out, lbl.Render(" loading…"))
	}
	for _, f := range files {
		path := termtext.SanitizeLine(f.Path)
		st := m.th.fg(m.th.secondary)
		if models.MatchesDefault(f.Path) {
			st = m.th.fg(m.th.text)
		}
		size := fmt.Sprintf("%9s ", humanSize(f.Size))
		out = append(out, lbl.Render(size)+m.link(st.Render(path), hit.URL+"/blob/main/"+f.Path))
	}
	return out
}

// ---------- modal ----------

func (m *model) modalView() string {
	title := map[modalKind]string{modalOpen: "Open document", modalSchema: "Extraction schema", modalSearch: "Search Hugging Face"}[m.modal]
	w := min(76, m.w-4)
	m.input.SetWidth(w - 6)
	hint := "enter confirm · esc cancel"
	if m.modal != modalSearch {
		hint = "tab complete · " + hint
	}
	body := lipgloss.JoinVertical(lipgloss.Left,
		m.th.bold(m.th.action).Render(title),
		"",
		m.input.View(),
		"",
		m.th.fg(m.th.muted).Render(hint),
	)
	return lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(m.th.borderFocus).
		Padding(1, 2).Width(w).Render(body)
}

func humanSize(n int64) string {
	if n >= 1e6 {
		return fmt.Sprintf("%.1f MB", float64(n)/1e6)
	}
	return fmt.Sprintf("%d kB", max(1, (n+500)/1000))
}
