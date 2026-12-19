// Package tui is the terminal user interface for ocrkit.
package tui

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/lipgloss"
	"github.com/muesli/termenv"

	"github.com/ocrkit/ocrkit/app"
	"github.com/ocrkit/ocrkit/doc"
	"github.com/ocrkit/ocrkit/hub"
	"github.com/ocrkit/ocrkit/models"
)

// Run starts the TUI. initial optionally pre-fills (and processes) a file.
func Run(store *models.Store, initial string) error {
	m := newModel(store, initial)
	_, err := tea.NewProgram(m, tea.WithAltScreen()).Run()
	return err
}

type screen int

const (
	scrProcess screen = iota
	scrModels
	scrHub
)

var formats = []struct{ key, name, ext string }{
	{"m", "Markdown", ".md"}, {"t", "Text", ".txt"}, {"j", "JSON", ".json"},
	{"e", "Extract", ".extract.json"}, {"c", "CSV", ".csv"},
}

var (
	accent   = lipgloss.AdaptiveColor{Light: "#2f6fec", Dark: "#7aa2f7"}
	muted    = lipgloss.AdaptiveColor{Light: "#6b7280", Dark: "#8b93a3"}
	okColor  = lipgloss.AdaptiveColor{Light: "#15803d", Dark: "#4ade80"}
	badColor = lipgloss.AdaptiveColor{Light: "#c2410c", Dark: "#fb923c"}

	titleStyle = lipgloss.NewStyle().Bold(true).Foreground(accent)
	tabOn      = lipgloss.NewStyle().Bold(true).Foreground(lipgloss.Color("#ffffff")).Background(accent).Padding(0, 1)
	tabOff     = lipgloss.NewStyle().Foreground(muted).Padding(0, 1)
	mutedStyle = lipgloss.NewStyle().Foreground(muted)
	okStyle    = lipgloss.NewStyle().Foreground(okColor)
	badStyle   = lipgloss.NewStyle().Foreground(badColor)
	selStyle   = lipgloss.NewStyle().Foreground(accent).Bold(true)
	boxStyle   = lipgloss.NewStyle().Border(lipgloss.RoundedBorder()).BorderForeground(muted).Padding(0, 1)
	labelStyle = lipgloss.NewStyle().Foreground(muted).Width(9)
)

type model struct {
	store  *models.Store
	screen screen
	w, h   int
	spin   spinner.Model
	busy   string
	status string
	errMsg string

	// process
	path, schema textinput.Model
	focus        int // 0 path, 1 schema, -1 output
	langIdx      int
	result       *app.Result
	format       int
	csvKind      int
	view         viewport.Model

	// models
	packSel int

	// hub
	query    textinput.Model
	hits     []hub.Model
	hitSel   int
	files    []hub.File
	repo     string
	hubFocus int // 0 query, 1 results, 2 files
}

func newModel(store *models.Store, initial string) *model {
	p := textinput.New()
	p.Placeholder = "path to image or PDF (Tab completes)"
	p.Prompt = ""
	p.Focus()
	s := textinput.New()
	s.Placeholder = "optional: schema.json for field extraction"
	s.Prompt = ""
	q := textinput.New()
	q.Placeholder = "search Hugging Face ONNX models, e.g. paddleocr"
	q.Prompt = "› "
	sp := spinner.New()
	sp.Spinner = spinner.Dot
	m := &model{store: store, path: p, schema: s, query: q, spin: sp, view: viewport.New(80, 20)}
	for i, pk := range models.Packs() {
		if pk.Name == "english" {
			m.langIdx = i
		}
	}
	if initial != "" {
		m.path.SetValue(initial)
	}
	return m
}

// ---- messages ----

type doneMsg struct {
	res *app.Result
	err error
}
type pullMsg struct{ err error }
type searchMsg struct {
	hits []hub.Model
	err  error
}
type filesMsg struct {
	files []hub.File
	err   error
}
type installMsg struct {
	in  *models.Installed
	err error
}

func (m *model) Init() tea.Cmd {
	if m.path.Value() != "" {
		return tea.Batch(textinput.Blink, m.runOCR())
	}
	return textinput.Blink
}

func (m *model) lang() string { return models.Packs()[m.langIdx].Name }

func (m *model) runOCR() tea.Cmd {
	path := strings.TrimSpace(m.path.Value())
	schemaPath := strings.TrimSpace(m.schema.Value())
	lang := m.lang()
	m.busy, m.errMsg = "Processing "+filepath.Base(path), ""
	return tea.Batch(m.spin.Tick, func() tea.Msg {
		data, err := os.ReadFile(expand(path))
		if err != nil {
			return doneMsg{err: err}
		}
		var schema *doc.Schema
		if schemaPath != "" {
			b, err := os.ReadFile(expand(schemaPath))
			if err != nil {
				return doneMsg{err: err}
			}
			if schema, err = doc.ParseSchema(b); err != nil {
				return doneMsg{err: err}
			}
		}
		res, err := app.Process(m.store, app.Request{Data: data, Name: filepath.Base(path), Schema: schema, DayFirst: true, Spec: models.Spec{Lang: lang}})
		return doneMsg{res, err}
	})
}

func expand(p string) string {
	if strings.HasPrefix(p, "~/") {
		if h, err := os.UserHomeDir(); err == nil {
			return filepath.Join(h, p[2:])
		}
	}
	return p
}

func complete(p string) string {
	matches, _ := filepath.Glob(expand(p) + "*")
	if len(matches) == 0 {
		return p
	}
	prefix := matches[0]
	for _, mm := range matches[1:] {
		for !strings.HasPrefix(mm, prefix) {
			prefix = prefix[:len(prefix)-1]
		}
	}
	if len(matches) == 1 {
		if st, err := os.Stat(prefix); err == nil && st.IsDir() {
			prefix += string(filepath.Separator)
		}
	}
	return prefix
}

func (m *model) output() string {
	if m.result == nil {
		return ""
	}
	switch formats[m.format].key {
	case "m":
		return m.result.Markdown
	case "t":
		return m.result.Text
	case "j":
		b, _ := m.result.Document.JSON(true)
		return string(b)
	case "e":
		b, _ := json.MarshalIndent(m.result.Extraction, "", "  ")
		return string(b)
	case "c":
		b, err := doc.CSV(m.result.Document, m.result.Extraction, doc.CSVKinds[m.csvKind], -1)
		if err != nil {
			return err.Error()
		}
		return string(b)
	}
	return ""
}

func (m *model) refreshView() {
	m.view.SetContent(m.output())
	m.view.GotoTop()
}

func (m *model) layout() {
	m.view.Width = max(20, m.w-4)
	m.view.Height = max(5, m.h-14)
	m.path.Width = max(20, m.w-16)
	m.schema.Width = max(20, m.w-16)
	m.query.Width = max(20, m.w-8)
}

// ---- update ----

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.w, m.h = msg.Width, msg.Height
		m.layout()
		return m, nil
	case spinner.TickMsg:
		if m.busy == "" {
			return m, nil
		}
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		return m, cmd
	case doneMsg:
		m.busy = ""
		if msg.err != nil {
			m.errMsg = msg.err.Error()
			return m, nil
		}
		m.result = msg.res
		m.status = fmt.Sprintf("%d page(s), %d lines in %v", len(msg.res.Document.Pages), msg.res.Document.LineCount(), msg.res.Elapsed.Round(time.Millisecond))
		m.focus = -1
		m.path.Blur()
		m.schema.Blur()
		m.refreshView()
		return m, nil
	case pullMsg:
		m.busy = ""
		if msg.err != nil {
			m.errMsg = msg.err.Error()
		} else {
			m.status = "download complete"
		}
		return m, nil
	case searchMsg:
		m.busy = ""
		m.hits, m.hitSel, m.files = msg.hits, 0, nil
		if msg.err != nil {
			m.errMsg = msg.err.Error()
		} else {
			m.hubFocus = 1
			m.query.Blur()
		}
		return m, nil
	case filesMsg:
		m.busy = ""
		if msg.err != nil {
			m.errMsg = msg.err.Error()
		} else {
			m.files, m.hubFocus = msg.files, 2
		}
		return m, nil
	case installMsg:
		m.busy = ""
		if msg.err != nil {
			m.errMsg = msg.err.Error()
			return m, nil
		}
		var parts []string
		for _, md := range msg.in.Models {
			if md.Compatible {
				parts = append(parts, okStyle.Render("✓ hf:"+msg.in.Repo+"/"+md.Path))
			} else {
				parts = append(parts, badStyle.Render("✗ "+md.Path+" ("+strings.Join(md.Unsupported, ",")+")"))
			}
		}
		m.status = fmt.Sprintf("installed %s: %s", msg.in.Repo, strings.Join(parts, "  "))
		return m, nil
	case tea.KeyMsg:
		return m.key(msg)
	}
	return m, nil
}

func (m *model) key(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch k.String() {
	case "ctrl+c":
		return m, tea.Quit
	case "f1":
		m.screen = scrProcess
		return m, nil
	case "f2":
		m.screen = scrModels
		return m, nil
	case "f3":
		m.screen = scrHub
		if m.hubFocus == 0 {
			m.query.Focus()
		}
		return m, nil
	case "ctrl+t":
		m.screen = (m.screen + 1) % 3
		return m, nil
	}
	m.errMsg = ""
	switch m.screen {
	case scrProcess:
		return m.keyProcess(k)
	case scrModels:
		return m.keyModels(k)
	default:
		return m.keyHub(k)
	}
}

func (m *model) keyProcess(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	if m.focus >= 0 { // editing inputs
		in := &m.path
		if m.focus == 1 {
			in = &m.schema
		}
		switch k.String() {
		case "enter":
			if m.path.Value() != "" && m.busy == "" {
				return m, m.runOCR()
			}
			return m, nil
		case "tab":
			in.SetValue(complete(in.Value()))
			in.CursorEnd()
			return m, nil
		case "up", "down":
			in.Blur()
			m.focus = 1 - m.focus
			if m.focus == 0 {
				m.path.Focus()
			} else {
				m.schema.Focus()
			}
			return m, nil
		case "ctrl+l":
			m.langIdx = (m.langIdx + 1) % len(models.Packs())
			return m, nil
		case "esc":
			if m.result != nil {
				in.Blur()
				m.focus = -1
			}
			return m, nil
		case "q":
			if in.Value() == "" && m.result == nil {
				return m, tea.Quit
			}
		}
		var cmd tea.Cmd
		*in, cmd = in.Update(k)
		return m, cmd
	}
	switch k.String() {
	case "q":
		return m, tea.Quit
	case "i", "/", "o":
		m.focus = 0
		m.path.Focus()
		return m, textinput.Blink
	case "ctrl+l", "L":
		m.langIdx = (m.langIdx + 1) % len(models.Packs())
		return m, nil
	case "r":
		if m.busy == "" && m.path.Value() != "" {
			return m, m.runOCR()
		}
	case "tab", "right":
		m.format = (m.format + 1) % len(formats)
		m.refreshView()
		return m, nil
	case "shift+tab", "left":
		m.format = (m.format + len(formats) - 1) % len(formats)
		m.refreshView()
		return m, nil
	case "k":
		if formats[m.format].key == "c" {
			m.csvKind = (m.csvKind + 1) % len(doc.CSVKinds)
			m.refreshView()
		}
		return m, nil
	case "s":
		if m.result != nil {
			base := strings.TrimSuffix(filepath.Base(m.path.Value()), filepath.Ext(m.path.Value()))
			ext := formats[m.format].ext
			if formats[m.format].key == "c" {
				ext = "." + doc.CSVKinds[m.csvKind] + ".csv"
			}
			name := base + ext
			if err := os.WriteFile(name, []byte(m.output()), 0o644); err != nil {
				m.errMsg = err.Error()
			} else {
				m.status = "saved " + name
			}
		}
		return m, nil
	case "y":
		if m.result != nil {
			termenv.Copy(m.output())
			m.status = "copied to clipboard (OSC 52)"
		}
		return m, nil
	}
	for i, f := range formats {
		if k.String() == f.key && !(f.key == "k") {
			m.format = i
			m.refreshView()
			return m, nil
		}
	}
	var cmd tea.Cmd
	m.view, cmd = m.view.Update(k)
	return m, cmd
}

func (m *model) keyModels(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	packs := models.Packs()
	switch k.String() {
	case "q":
		return m, tea.Quit
	case "up", "k":
		m.packSel = max(0, m.packSel-1)
	case "down", "j":
		m.packSel = min(len(packs)-1, m.packSel+1)
	case "enter", "d":
		if m.busy != "" {
			return m, nil
		}
		p := packs[m.packSel]
		m.busy = "Downloading " + p.Name
		return m, tea.Batch(m.spin.Tick, func() tea.Msg {
			for _, r := range p.Files() {
				if _, err := m.store.Fetch(r); err != nil {
					return pullMsg{err}
				}
			}
			return pullMsg{}
		})
	case "u":
		m.langIdx = m.packSel
		m.status = "language set to " + packs[m.packSel].Name
	}
	return m, nil
}

func (m *model) keyHub(k tea.KeyMsg) (tea.Model, tea.Cmd) {
	switch m.hubFocus {
	case 0:
		switch k.String() {
		case "enter":
			q := m.query.Value()
			m.busy = "Searching " + q
			return m, tea.Batch(m.spin.Tick, func() tea.Msg {
				h, err := hub.Search(q, true, 40)
				return searchMsg{h, err}
			})
		case "esc":
			if len(m.hits) > 0 {
				m.query.Blur()
				m.hubFocus = 1
			}
			return m, nil
		}
		var cmd tea.Cmd
		m.query, cmd = m.query.Update(k)
		return m, cmd
	case 1:
		switch k.String() {
		case "q":
			return m, tea.Quit
		case "/", "esc":
			m.hubFocus = 0
			m.query.Focus()
			return m, textinput.Blink
		case "up", "k":
			m.hitSel = max(0, m.hitSel-1)
		case "down", "j":
			m.hitSel = min(len(m.hits)-1, m.hitSel+1)
		case "enter":
			if len(m.hits) == 0 {
				return m, nil
			}
			m.repo = m.hits[m.hitSel].ID
			m.busy = "Listing " + m.repo
			repo := m.repo
			return m, tea.Batch(m.spin.Tick, func() tea.Msg {
				_, f, err := models.RemoteFiles(repo, "", nil)
				return filesMsg{f, err}
			})
		}
	case 2:
		switch k.String() {
		case "q":
			return m, tea.Quit
		case "esc", "backspace":
			m.hubFocus = 1
		case "i":
			if m.busy != "" {
				return m, nil
			}
			repo := m.repo
			m.busy = "Installing " + repo + " (onnx, txt, json, yml files)"
			return m, tea.Batch(m.spin.Tick, func() tea.Msg {
				in, err := m.store.Install(repo, "", nil, nil)
				return installMsg{in, err}
			})
		}
	}
	return m, nil
}

// ---- view ----

func (m *model) View() string {
	if m.w == 0 {
		return ""
	}
	var b strings.Builder
	tabs := []string{"F1 Process", "F2 Models", "F3 Hugging Face"}
	var ts []string
	for i, t := range tabs {
		if screen(i) == m.screen {
			ts = append(ts, tabOn.Render(t))
		} else {
			ts = append(ts, tabOff.Render(t))
		}
	}
	b.WriteString(titleStyle.Render("ocrkit") + "  " + strings.Join(ts, " ") + "\n\n")
	switch m.screen {
	case scrProcess:
		b.WriteString(m.viewProcess())
	case scrModels:
		b.WriteString(m.viewModels())
	case scrHub:
		b.WriteString(m.viewHub())
	}
	b.WriteString("\n")
	if m.busy != "" {
		b.WriteString(m.spin.View() + " " + m.busy + "\n")
	} else if m.errMsg != "" {
		b.WriteString(badStyle.Render("error: "+m.errMsg) + "\n")
	} else if m.status != "" {
		b.WriteString(mutedStyle.Render(m.status) + "\n")
	}
	return b.String()
}

func (m *model) viewProcess() string {
	var b strings.Builder
	b.WriteString(labelStyle.Render("File") + m.path.View() + "\n")
	b.WriteString(labelStyle.Render("Schema") + m.schema.View() + "\n")
	b.WriteString(labelStyle.Render("Language") + selStyle.Render(m.lang()) + mutedStyle.Render("  (ctrl+l to change)") + "\n\n")
	if m.result == nil {
		b.WriteString(mutedStyle.Render("enter: run  tab: complete path  ↑/↓: switch field  F2: language packs  F3: model hub  ctrl+c: quit"))
		return b.String()
	}
	var ft []string
	for i, f := range formats {
		label := f.name
		if f.key == "c" {
			label += ":" + doc.CSVKinds[m.csvKind]
		}
		if i == m.format {
			ft = append(ft, tabOn.Render(f.key+" "+label))
		} else {
			ft = append(ft, tabOff.Render(f.key+" "+label))
		}
	}
	b.WriteString(strings.Join(ft, "") + "\n")
	b.WriteString(boxStyle.Width(m.w-2).Render(m.view.View()) + "\n")
	help := "←/→ format  ↑/↓ scroll  s save  y copy  r rerun  i new file  q quit"
	if formats[m.format].key == "c" {
		help = "k csv kind  " + help
	}
	b.WriteString(mutedStyle.Render(help))
	return b.String()
}

func (m *model) viewModels() string {
	var b strings.Builder
	b.WriteString(titleStyle.Render("Language packs") + "\n")
	for i, p := range models.Packs() {
		cursor := "  "
		name := p.Name
		if i == m.packSel {
			cursor = selStyle.Render("› ")
			name = selStyle.Render(name)
		}
		st := mutedStyle.Render(fmt.Sprintf("%5.0f MB", p.SizeMB()))
		if ok, where := m.store.PackStatus(p.Name); ok {
			st = okStyle.Render(fmt.Sprintf("%8s", where))
		}
		b.WriteString(fmt.Sprintf("%s%-10s %s  %s\n", cursor, name, st, mutedStyle.Render(truncate(p.Covers, m.w-36))))
	}
	if inst := m.store.List(); len(inst) > 0 {
		b.WriteString("\n" + titleStyle.Render("Installed from Hugging Face") + "\n")
		for _, in := range inst {
			b.WriteString(fmt.Sprintf("  %s %s\n", in.Repo, mutedStyle.Render(fmt.Sprintf("@%.7s, %d files", in.Revision, len(in.Files)))))
			for _, md := range in.Models {
				mark := okStyle.Render("✓")
				if !md.Compatible {
					mark = badStyle.Render("✗ " + strings.Join(md.Unsupported, ","))
				}
				b.WriteString(fmt.Sprintf("    %s %s\n", mark, mutedStyle.Render("hf:"+in.Repo+"/"+md.Path)))
			}
		}
	}
	b.WriteString("\n" + mutedStyle.Render("↑/↓ select  enter download  u use for OCR  q quit"))
	return b.String()
}

func (m *model) viewHub() string {
	var b strings.Builder
	b.WriteString(m.query.View() + "\n\n")
	if m.hubFocus == 2 {
		b.WriteString(titleStyle.Render(m.repo) + "\n")
		maxRows := max(3, m.h-12)
		for i, f := range m.files {
			if i >= maxRows {
				b.WriteString(mutedStyle.Render(fmt.Sprintf("  … %d more\n", len(m.files)-i)))
				break
			}
			b.WriteString(fmt.Sprintf("  %-60s %s\n", truncate(f.Path, 60), mutedStyle.Render(fmt.Sprintf("%8.1f MB", float64(f.Size)/1e6))))
		}
		b.WriteString("\n" + mutedStyle.Render("i install (onnx/txt/json/yml)  esc back"))
		return b.String()
	}
	maxRows := max(3, m.h-10)
	start := max(0, m.hitSel-maxRows+1)
	for i := start; i < len(m.hits) && i < start+maxRows; i++ {
		h := m.hits[i]
		cursor, id := "  ", h.ID
		if i == m.hitSel && m.hubFocus == 1 {
			cursor, id = selStyle.Render("› "), selStyle.Render(h.ID)
		}
		b.WriteString(fmt.Sprintf("%s%s  %s\n", cursor, id, mutedStyle.Render(fmt.Sprintf("↓%d ♥%d %s", h.Downloads, h.Likes, h.PipelineTag))))
	}
	if len(m.hits) == 0 {
		b.WriteString(mutedStyle.Render("enter to search · results are ONNX-tagged repositories sorted by downloads"))
	} else {
		b.WriteString("\n" + mutedStyle.Render("↑/↓ select  enter files  / new search  q quit"))
	}
	return b.String()
}

func truncate(s string, n int) string {
	if n < 4 {
		n = 4
	}
	r := []rune(s)
	if len(r) <= n {
		return s
	}
	return string(r[:n-1]) + "…"
}
