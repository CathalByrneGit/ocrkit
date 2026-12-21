package tui

import (
	"encoding/json"
	"fmt"
	"path/filepath"
	"sort"
	"strings"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	onnx "github.com/CathalByrneGit/goonnx"
	"go.kenn.io/kit/tui/helplayout"
	"go.kenn.io/kit/tui/helprender"
	"go.kenn.io/kit/tui/markdownrender"
	"go.kenn.io/kit/tui/screen"
	"go.kenn.io/kit/tui/splitlayout"
	"go.kenn.io/kit/tui/termtext"

	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/hub"
	"github.com/CathalByrneGit/ocrkit/models"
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
		out = screen.OverlayCentered(m.dim(out), m.modalView(), m.w, m.h)
	} else if m.settingsOpen {
		out = screen.OverlayCentered(m.dim(out), m.settingsView(), m.w, m.h)
	}
	return out
}

// dim greys out the screen under an overlay, so what shows round the
// panel's edges reads as background, not as part of it.
func (m *model) dim(s string) string {
	st := m.th.fg(m.th.border)
	lines := strings.Split(s, "\n")
	for i, l := range lines {
		lines[i] = st.Render(ansi.Strip(l))
	}
	return strings.Join(lines, "\n")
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
	using := m.modelName()
	if w := screen.Width(using); w > 32 {
		using = screen.Truncate(using, 31) + "…"
	}
	right := m.th.fg(m.th.muted).Render(fmt.Sprintf("%s · %s · goonnx %s · %s ", using, m.preset(), onnx.Version, onnx.SIMD()))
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
	nav := []helplayout.HelpItem{k("1-3", "screens"), k("tab", "focus"), k("j/k", "move"), k("L", "next model"), k("A", "settings"), k("q", "quit")}
	var act []helplayout.HelpItem
	switch m.screen {
	case scrDocs:
		act = []helplayout.HelpItem{k("o", "open"), k("[ ]", "format"), k("v", "csv kind"), k("r", "raw"), k("s", "save"), k("y", "copy"), k("S", "schema"), k("R", "re-run"), k("x", "remove")}
	case scrModels:
		act = []helplayout.HelpItem{k("enter", "use (downloads a pack first)"), k("x", "remove pack")}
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
		return "Models", m.modelList(listW, listH), "Details", m.modelDetail(detW)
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
			if n := len(d.res.Document.Pages); n > 1 {
				meta = fmt.Sprintf("%d pages", n)
			} else {
				meta = fmt.Sprintf("%d lines", d.res.Document.LineCount())
			}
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
	info := m.th.fg(m.th.muted).Render(fmt.Sprintf(" %s · %d lines · %v · schema %s",
		pages(len(d.res.Document.Pages)), d.res.Document.LineCount(), d.res.Elapsed.Round(1e6), orDash(filepath.Base(m.schemaPath))))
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
	if m.format == 3 && !m.raw {
		return m.extractLines(d, w)
	}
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
	var out []string
	a, b := window(m.modelSel, len(m.sets), h-2)
	for i := a; i < b; i++ {
		st := m.sets[i]
		if i == 0 || st.Kind != m.sets[i-1].Kind {
			title := " models (reviewed)"
			if st.Kind != "catalogue" {
				title = " other models (not reviewed)"
			}
			out = append(out, m.th.bold(m.th.muted).Render(title))
		}
		name := st.Name
		if st.Kind != "catalogue" {
			name = strings.TrimPrefix(name, st.Repo+" · ")
			if name == st.Repo {
				name = lastParts(st.Repo, 1)
			}
		}
		name = termtext.Truncate(termtext.SanitizeLine(name), max(4, w-14), "…")
		if st.ID == m.modelID {
			name += " ●"
		}
		meta := humanSize(st.Size)
		switch {
		case !st.Compatible:
			meta = m.th.fg(m.th.danger).Render("unsupported")
		case st.Ready:
			meta = m.th.fg(m.th.success).Render("✓ ") + meta
		}
		out = append(out, m.row(i == m.modelSel, name, meta, w))
	}
	return out
}

func lastParts(p string, n int) string {
	parts := strings.Split(p, "/")
	if len(parts) > n {
		parts = parts[len(parts)-n:]
	}
	return strings.Join(parts, "/")
}

// pipeline lists the models the next run will use.
func (m *model) pipeline() []string {
	det, rec, dict := m.store.Describe(models.Spec{Model: m.modelID})
	lbl := m.th.fg(m.th.muted)
	return []string{
		m.th.bold(m.th.text).Render(" Next run uses ") + m.th.fg(m.th.purple).Render(termtext.SanitizeLine(m.modelName())),
		lbl.Render(" detection   ") + strings.TrimPrefix(det, "hf:"),
		lbl.Render(" recognition ") + strings.TrimPrefix(rec, "hf:"),
		lbl.Render(" characters  ") + orDash(strings.TrimPrefix(dict, "hf:")),
		lbl.Render(" settings    ") + m.preset() + lbl.Render("  (A to change)"),
		"",
	}
}

func (m *model) modelDetail(w int) []string {
	lbl := m.th.fg(m.th.muted)
	out := m.pipeline()
	if m.modelSel >= len(m.sets) {
		return out
	}
	st := m.sets[m.modelSel]
	file := func(label, ref string) {
		if ref == "" {
			return
		}
		r, err := models.ParseRef(ref)
		if err != nil || r.Repo == "" {
			out = append(out, lbl.Render(label)+termtext.SanitizeLine(ref))
			return
		}
		out = append(out, lbl.Render(label)+m.link(lastParts(r.Path, 3), hub.RepoURL(r.Repo)+"/blob/"+orMain(r.Rev)+"/"+r.Path))
	}
	out = append(out, m.th.bold(m.th.text).Render(" "+termtext.SanitizeLine(st.Name)))
	if st.Kind == "catalogue" {
		out = append(out, lbl.Render(" reviewed: runs fully in ocrkit, checked on test pages"), "")
	} else {
		out = append(out, " "+m.link(st.Repo, st.URL), lbl.Render(" not reviewed: installed from search"), "")
	}
	switch {
	case !st.Compatible:
		out = append(out, lbl.Render(" status     ")+m.th.fg(m.th.danger).Render(strings.Join(st.Problems, "; ")))
	case st.Ready:
		out = append(out, lbl.Render(" status     ")+m.th.fg(m.th.success).Render("ready")+lbl.Render(" — enter uses it"))
	default:
		out = append(out, lbl.Render(" status     ")+m.th.fg(m.th.warning).Render("not downloaded — enter downloads and uses it"))
	}
	if st.Covers != "" {
		out = append(out, lbl.Render(" languages  ")+st.Covers)
	}
	out = append(out, lbl.Render(" size       ")+humanSize(st.Size))
	if st.Kind == "catalogue" {
		if st.Score != "" {
			out = append(out, lbl.Render(" read right ")+st.Score)
		}
		if st.Note != "" {
			out = append(out, lbl.Render(" note       ")+st.Note)
		}
		if last := m.lastInfo(); last != "" {
			out = append(out, "", m.th.bold(m.th.text).Render(" Last run"), lbl.Render(" "+last))
		}
		return out
	}
	file(" recogniser ", st.Rec)
	file(" detector   ", st.Det)
	if st.DetNote != "" {
		out = append(out, lbl.Render("            "+st.DetNote))
	}
	file(" characters ", st.Dict)
	file(" config     ", st.Config)
	if st.Compatible {
		for _, p := range st.Problems {
			out = append(out, lbl.Render(" note       ")+m.th.fg(m.th.warning).Render(p))
		}
	}
	if st.Kind != "catalogue" {
		out = append(out, "", lbl.Render(" Input layout, normalisation and the CTC blank are detected when the model"),
			lbl.Render(" loads; override them under A → model input if a model reads poorly."))
	}
	if last := m.lastInfo(); last != "" {
		out = append(out, "", m.th.bold(m.th.text).Render(" Last run"), lbl.Render(" "+last))
	}
	return out
}

// lastInfo summarises how the most recent result's recogniser was fed.
func (m *model) lastInfo() string {
	for i := len(m.docs) - 1; i >= 0; i-- {
		if r := m.docs[i].res; r != nil {
			ri := r.Model.Rec
			s := fmt.Sprintf("rec %s · %s · %s · blank %s", ri.Input, ri.Output, ri.Color, ri.Blank)
			if ri.Words {
				s += " · word by word"
			}
			if ri.Calibrated != "" {
				s += " · calibrated: " + ri.Calibrated
			}
			return s
		}
	}
	return ""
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
		name := termtext.Truncate(termtext.SanitizeLine(hit.ID), max(4, w-18), "…")
		meta := "↓" + short(hit.Downloads)
		if hit.UsedStorage > 0 {
			meta = sizeOrUnknown(hit.UsedStorage) + " " + meta
		}
		out = append(out, m.row(i == m.hitSel, name, meta, w))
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
		lbl.Render(" downloads ") + fmt.Sprint(hit.Downloads) + lbl.Render("   likes ") + fmt.Sprint(hit.Likes) + lbl.Render("   size ") + sizeOrUnknown(hit.UsedStorage),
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
		out = append(out, lbl.Render(size)+m.link(st.Render(path), hit.URL+"/blob/"+orMain(m.fileRev[hit.ID])+"/"+f.Path))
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

// ---------- extract summary ----------

// extractLines renders schema fields with source, confidence and review
// flags, then key/values and entities; r shows the raw JSON.
func (m *model) extractLines(d *docEntry, w int) []string {
	ex := d.res.Extraction
	lbl := m.th.fg(m.th.muted)
	review := d.res.Settings.ReviewBelow
	var out []string
	if len(ex.Fields) > 0 {
		// nested objects show as indented groups: bill_to / name, email
		flat := doc.FlattenObjects(ex.Fields, "", map[string]any{})
		names := make([]string, 0, len(flat))
		flagged := 0
		for k, v := range flat {
			names = append(names, k)
			if ex.Sources[k].Review || !found(ex.Sources[k].Method, v) {
				flagged++
			}
		}
		// schema order, as written; anything else after, by name
		at := map[string]int{}
		for i, p := range m.schema.Paths() {
			at[p] = i + 1
		}
		sort.SliceStable(names, func(i, j int) bool {
			a, b := at[names[i]], at[names[j]]
			if a == 0 || b == 0 {
				if a == b {
					return names[i] < names[j]
				}
				return a != 0
			}
			return a < b
		})
		head := m.th.bold(m.th.text).Render("Fields")
		if flagged > 0 {
			head += m.th.fg(m.th.warning).Render(fmt.Sprintf("  %d to check", flagged))
		} else {
			head += m.th.fg(m.th.success).Render(fmt.Sprintf("  all %d found, above %.0f%%", len(names), review*100))
		}
		out = append(out, head)
		short := func(k string) (string, string) { // parent path, indented leaf
			i := strings.LastIndexByte(k, '.')
			if i < 0 {
				return "", k
			}
			return k[:i], strings.Repeat("  ", strings.Count(k, ".")) + k[i+1:]
		}
		nameW := 0
		for _, k := range names {
			_, leaf := short(k)
			nameW = max(nameW, len(leaf))
		}
		group := ""
		for _, k := range names {
			src := ex.Sources[k]
			parent, leaf := short(k)
			if parent != group {
				// print each newly entered level: "bill_to", "  address"
				parts := strings.Split(parent, ".")
				old := strings.Split(group, ".")
				same := 0
				for group != "" && same < min(len(parts), len(old)) && parts[same] == old[same] {
					same++
				}
				for i := same; i < len(parts) && parent != ""; i++ {
					out = append(out, strings.Repeat(" ", 6)+strings.Repeat("  ", i)+lbl.Render(parts[i]))
				}
				group = parent
			}
			val := termtext.SanitizeLine(fmtField(flat[k]))
			var conf string
			ok := found(src.Method, flat[k])
			switch {
			case !ok:
				conf = m.th.fg(m.th.danger).Render("  no value")
			default:
				c := m.th.success
				if src.Review {
					c = m.th.warning
				}
				conf = m.th.fg(c).Render(fmt.Sprintf("%4.0f%%", src.Confidence*100))
				if src.Review {
					conf += m.th.fg(m.th.warning).Render(" review")
				}
			}
			out = append(out, fmt.Sprintf("%s %-*s %s", conf, nameW, leaf, m.th.bold(m.th.text).Render(termtext.Truncate(val, max(10, w-nameW-16), "…"))))
			if src.Method != "missing" && src.Method != "" {
				cite := "found by " + strings.ReplaceAll(src.Method, "_", " ")
				if src.Page > 0 {
					cite += fmt.Sprintf(" on page %d", src.Page)
				}
				if src.Line != "" {
					cite += " · “" + termtext.SanitizeLine(src.Line) + "”"
				}
				out = append(out, lbl.Render(strings.Repeat(" ", 7+nameW)+termtext.Truncate(cite, max(10, w-nameW-9), "…")))
			}
		}
		out = append(out, "")
	} else {
		out = append(out, lbl.Render("No schema loaded: press S to load one (or run `ocrkit schema <sample>` to suggest one)."), "")
	}
	if len(ex.Pairs) > 0 {
		out = append(out, m.th.bold(m.th.text).Render("Key / values"))
		for _, kv := range ex.Pairs {
			out = append(out, termtext.Truncate(lbl.Render(termtext.SanitizeLine(kv.Key)+": ")+termtext.SanitizeLine(kv.Value), w-1, "…"))
		}
		out = append(out, "")
	}
	if len(ex.Entities) > 0 {
		out = append(out, m.th.bold(m.th.text).Render("Entities"))
		for _, e := range ex.Entities {
			out = append(out, lbl.Render(fmt.Sprintf("%-8s", e.Type))+termtext.SanitizeLine(e.Text))
		}
	}
	return append(out, "", lbl.Render("r shows the raw JSON"))
}

// found: the source found something and the value holds something. A table
// whose header matched but whose rows gave nothing is not found.
func found(method string, v any) bool {
	if method == "" || method == "missing" {
		return false
	}
	switch t := v.(type) {
	case nil:
		return false
	case string:
		return strings.TrimSpace(t) != ""
	case []any:
		return len(t) > 0
	case []map[string]any:
		return len(t) > 0
	}
	return true
}

func fmtField(v any) string {
	switch t := v.(type) {
	case nil:
		return "—"
	case []map[string]any:
		return fmt.Sprintf("%d row(s)", len(t))
	case []any:
		parts := make([]string, len(t))
		for i, x := range t {
			parts[i] = fmtField(x)
		}
		return strings.Join(parts, ", ")
	case string:
		return t
	}
	b, _ := json.Marshal(v)
	return string(b)
}

// ---------- settings overlay ----------

func (m *model) settingsView() string {
	w := min(78, m.w-4)
	def := app.DefaultSettings()
	lbl := m.th.fg(m.th.muted)
	var presets []string
	for _, p := range presetOrder {
		if p == m.preset() {
			presets = append(presets, m.th.tabOn().Render(p))
		} else {
			presets = append(presets, m.th.tabOff().Render(p))
		}
	}
	if m.preset() == "custom" {
		presets = append(presets, m.th.tabOn().Render("custom"))
	}
	lines := []string{m.th.bold(m.th.action).Render("Advanced settings"), "", lbl.Render("preset ") + strings.Join(presets, ""), ""}
	for i, k := range knobs {
		var v, dv string
		if k.gets != nil {
			v, dv = nz(*k.gets(&m.settings), k.unset()), nz(*k.gets(&def), k.unset())
		} else if k.geti != nil {
			v, dv = fmt.Sprint(*k.geti(&m.settings)), fmt.Sprint(*k.geti(&def))
		} else {
			v, dv = fmt.Sprintf("%.2f", *k.get(&m.settings)), fmt.Sprintf("%.2f", *k.get(&def))
		}
		mark, st := "  ", m.th.fg(m.th.text)
		if i == m.setSel {
			mark, st = m.th.bold(m.th.action).Render("▌ "), m.th.bold(m.th.action)
		}
		changed := ""
		if v != dv {
			changed = m.th.fg(m.th.action).Render(" •") + lbl.Render(" default "+dv)
		}
		if i == 7 {
			lines = append(lines, "", lbl.Render("model input — auto detects these from the model"))
		}
		lines = append(lines, mark+st.Render(fmt.Sprintf("%-22s", k.label))+fmt.Sprintf("◂ %8s ▸", v)+changed)
	}
	lines = append(lines, "", lbl.Render(knobs[m.setSel].help), "",
		lbl.Render("j/k select · h/l adjust · p preset · r reset · esc done"),
		lbl.Render("Applies to the next run; R re-runs the selected document."))
	return lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(m.th.borderFocus).
		Padding(1, 2).Width(w).Render(strings.Join(lines, "\n"))
}

func sizeOrUnknown(n int64) string {
	if n <= 0 {
		return "?"
	}
	if n >= 1e9 {
		return fmt.Sprintf("%.1f GB", float64(n)/1e9)
	}
	return humanSize(n)
}

// pages: "1 page", "3 pages".
func pages(n int) string {
	if n == 1 {
		return "1 page"
	}
	return fmt.Sprintf("%d pages", n)
}
