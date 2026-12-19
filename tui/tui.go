// Package tui is ocrkit's terminal UI, built on Bubble Tea v2 and the kit
// terminal packages (split layout, Markdown rendering, help footer, overlays).
package tui

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"charm.land/bubbles/v2/spinner"
	"charm.land/bubbles/v2/textinput"
	"charm.land/bubbles/v2/viewport"
	tea "charm.land/bubbletea/v2"

	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/hub"
	"github.com/CathalByrneGit/ocrkit/models"
)

// Run starts the TUI; files are queued for OCR immediately.
func Run(store *models.Store, files ...string) error {
	_, err := tea.NewProgram(newModel(store, files)).Run()
	return err
}

type screenID int

const (
	scrDocs screenID = iota
	scrModels
	scrHub
)

var screenNames = []string{"Documents", "Models", "Hugging Face"}

type format struct{ name, ext string }

var formats = []format{{"Markdown", ".md"}, {"Text", ".txt"}, {"JSON", ".json"}, {"Extract", ".extract.json"}, {"CSV", ".csv"}}

type docStatus int

const (
	stQueued docStatus = iota
	stRunning
	stDone
	stFailed
)

type docEntry struct {
	path   string
	status docStatus
	res    *app.Result
	err    error
	page   int
	pages  int
}

type modalKind int

const (
	modalNone modalKind = iota
	modalOpen
	modalSchema
	modalSearch
)

type model struct {
	store *models.Store
	th    theme
	dark  bool
	w, h  int

	screen    screenID
	focusList bool
	spin      spinner.Model
	busy      string
	status    string
	errMsg    string

	modal modalKind
	input textinput.Model

	// documents
	docs       []*docEntry
	docSel     int
	schemaPath string
	schema     *doc.Schema
	format     int
	csvKind    int
	raw        bool
	view       viewport.Model
	viewKey    string // what the viewport currently shows

	// models
	modelSel int
	sets     []models.Set // language packs, then installed models
	modelID  string       // the chosen set

	// advanced settings overlay
	settings     app.Settings
	settingsOpen bool
	setSel       int

	// hub
	query    string
	hits     []hub.Model
	hitSel   int
	files    map[string][]hub.File
	fileRev  map[string]string // revision the files were listed at
	filesErr map[string]string
}

func newModel(store *models.Store, files []string) *model {
	in := textinput.New()
	in.Prompt = "› "
	m := &model{
		store: store, th: newTheme(true), dark: true, focusList: true,
		spin:  spinner.New(spinner.WithSpinner(spinner.Dot)),
		input: in, view: viewport.New(),
		files: map[string][]hub.File{}, fileRev: map[string]string{}, filesErr: map[string]string{},
		settings: app.DefaultSettings(),
	}
	m.sets, m.modelID = store.Sets(), "english"
	for _, f := range files {
		m.docs = append(m.docs, &docEntry{path: f})
	}
	return m
}

// modelName is the chosen model, for display.
func (m *model) modelName() string {
	for _, st := range m.sets {
		if st.ID == m.modelID {
			return st.Name
		}
	}
	return m.modelID
}

// ---------- messages ----------

type ocrProgressMsg struct {
	entry    *docEntry
	page, of int
}
type ocrDoneMsg struct {
	entry *docEntry
	res   *app.Result
	err   error
}
type pullDoneMsg struct {
	name string
	err  error
}
type searchDoneMsg struct {
	hits []hub.Model
	err  error
}
type filesDoneMsg struct {
	repo  string
	rev   string
	files []hub.File
	err   error
}
type installDoneMsg struct {
	in  *models.Installed
	err error
}

func (m *model) Init() tea.Cmd {
	return tea.Batch(tea.RequestBackgroundColor, m.nextJob())
}

// nextJob starts the next queued document, one at a time.
func (m *model) nextJob() tea.Cmd {
	for _, d := range m.docs {
		if d.status == stRunning {
			return nil
		}
	}
	for _, d := range m.docs {
		if d.status != stQueued {
			continue
		}
		d.status = stRunning
		entry, schema := d, m.schema
		spec := models.Spec{Model: m.modelID}
		st := m.settings
		m.busy = "OCR " + filepath.Base(d.path)
		return tea.Batch(m.spin.Tick, func() tea.Msg {
			data, err := os.ReadFile(expand(entry.path))
			if err != nil {
				return ocrDoneMsg{entry, nil, err}
			}
			res, err := app.Process(m.store, app.Request{
				Data: data, Name: filepath.Base(entry.path), Schema: schema, DayFirst: true,
				Spec: spec, Settings: &st,
				Progress: func(p, n int) { entry.page, entry.pages = p, n },
			})
			return ocrDoneMsg{entry, res, err}
		})
	}
	return nil
}

// ---------- update ----------

func (m *model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.w, m.h = msg.Width, msg.Height
		m.viewKey = "" // re-render content at the new width
		return m, nil
	case tea.BackgroundColorMsg:
		m.dark = msg.IsDark()
		m.th = newTheme(m.dark)
		m.viewKey = ""
		return m, nil
	case spinner.TickMsg:
		if m.busy == "" {
			return m, nil
		}
		var cmd tea.Cmd
		m.spin, cmd = m.spin.Update(msg)
		return m, cmd
	case ocrDoneMsg:
		m.busy = ""
		if msg.err != nil {
			msg.entry.status, msg.entry.err = stFailed, msg.err
			m.errMsg = filepath.Base(msg.entry.path) + ": " + msg.err.Error()
		} else {
			msg.entry.status, msg.entry.res = stDone, msg.res
			m.status = fmt.Sprintf("%s: %s, %d lines in %v", filepath.Base(msg.entry.path),
				pages(len(msg.res.Document.Pages)), msg.res.Document.LineCount(), msg.res.Elapsed.Round(time.Millisecond))
		}
		m.viewKey = ""
		return m, m.nextJob()
	case pullDoneMsg:
		m.busy = ""
		m.sets = m.store.Sets()
		if msg.err != nil {
			m.errMsg = msg.err.Error()
		} else {
			m.modelID = msg.name
			m.status = msg.name + " is ready and selected"
		}
		return m, nil
	case searchDoneMsg:
		m.busy = ""
		if msg.err != nil {
			m.errMsg = msg.err.Error()
			return m, nil
		}
		m.hits, m.hitSel = msg.hits, 0
		m.status = fmt.Sprintf("%d ONNX repositories for %q", len(msg.hits), m.query)
		return m, m.loadFiles()
	case filesDoneMsg:
		m.busy = ""
		if msg.err != nil {
			m.filesErr[msg.repo] = msg.err.Error()
		} else {
			m.files[msg.repo], m.fileRev[msg.repo] = msg.files, msg.rev
		}
		return m, nil
	case installDoneMsg:
		m.busy = ""
		m.sets = m.store.Sets()
		if msg.err != nil {
			m.errMsg = msg.err.Error()
			return m, nil
		}
		ok := 0
		for _, md := range msg.in.Models {
			if md.Compatible {
				ok++
			}
		}
		m.status = fmt.Sprintf("installed %s: %d of %d ONNX models run on goonnx", msg.in.Repo, ok, len(msg.in.Models))
		return m, nil
	case tea.KeyPressMsg:
		if m.modal != modalNone {
			return m.updateModal(msg)
		}
		if m.settingsOpen {
			return m.updateSettings(msg.String())
		}
		return m.updateKey(msg)
	}
	return m, nil
}

func (m *model) openModal(k modalKind, value, placeholder string) tea.Cmd {
	m.modal = k
	m.input.SetValue(value)
	m.input.Placeholder = placeholder
	m.input.CursorEnd()
	return m.input.Focus()
}

func (m *model) updateModal(k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch k.String() {
	case "esc":
		m.modal = modalNone
		m.input.Blur()
		return m, nil
	case "tab":
		if m.modal == modalOpen || m.modal == modalSchema {
			m.input.SetValue(complete(m.input.Value()))
			m.input.CursorEnd()
		}
		return m, nil
	case "enter":
		v := strings.TrimSpace(m.input.Value())
		kind := m.modal
		m.modal = modalNone
		m.input.Blur()
		return m, m.submitModal(kind, v)
	}
	var cmd tea.Cmd
	m.input, cmd = m.input.Update(k)
	return m, cmd
}

func (m *model) submitModal(kind modalKind, v string) tea.Cmd {
	m.errMsg = ""
	switch kind {
	case modalOpen:
		if v == "" {
			return nil
		}
		matches, _ := filepath.Glob(expand(v))
		if len(matches) == 0 {
			matches = []string{v}
		}
		for _, p := range matches {
			if st, err := os.Stat(p); err == nil && st.IsDir() {
				continue
			}
			m.docs = append(m.docs, &docEntry{path: p})
		}
		m.docSel = len(m.docs) - 1
		m.viewKey = ""
		return m.nextJob()
	case modalSchema:
		if v == "" {
			m.schema, m.schemaPath = nil, ""
			m.status = "schema cleared"
			return nil
		}
		b, err := os.ReadFile(expand(v))
		if err == nil {
			m.schema, err = doc.ParseSchema(b)
		}
		if err != nil {
			m.errMsg = err.Error()
			return nil
		}
		m.schemaPath = v
		m.status = fmt.Sprintf("schema %s: %d fields (press R to re-run a document)", filepath.Base(v), len(m.schema.Fields))
	case modalSearch:
		m.query = v
		m.busy = "searching Hugging Face for " + v
		return tea.Batch(m.spin.Tick, func() tea.Msg {
			h, err := hub.Search(v, true, 50)
			return searchDoneMsg{h, err}
		})
	}
	return nil
}

func (m *model) updateKey(k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	key := k.String()
	switch key {
	case "ctrl+c", "q":
		return m, tea.Quit
	case "1", "2", "3":
		m.screen = screenID(key[0] - '1')
		m.focusList = true
		if m.screen == scrModels {
			m.sets = m.store.Sets()
		}
		if m.screen == scrHub && len(m.hits) == 0 {
			return m, m.openModal(modalSearch, m.query, "search ONNX models, e.g. paddleocr")
		}
		return m, nil
	case "tab", "shift+tab":
		m.focusList = !m.focusList
		return m, nil
	case "A":
		m.settingsOpen = true
		return m, nil
	case "L": // cycle through models that are ready to use
		start := 0
		for i, st := range m.sets {
			if st.ID == m.modelID {
				start = i
			}
		}
		for k := 1; k <= len(m.sets); k++ {
			st := m.sets[(start+k)%len(m.sets)]
			if st.Ready && st.Compatible {
				m.modelID = st.ID
				break
			}
		}
		m.status = "model: " + m.modelName() + " (applies to newly opened documents; R re-runs)"
		return m, nil
	}
	m.errMsg = ""
	switch m.screen {
	case scrDocs:
		return m.keyDocs(key, k)
	case scrModels:
		return m.keyModels(key)
	default:
		return m.keyHub(key)
	}
}

func (m *model) current() *docEntry {
	if m.docSel >= 0 && m.docSel < len(m.docs) {
		return m.docs[m.docSel]
	}
	return nil
}

func (m *model) keyDocs(key string, k tea.KeyPressMsg) (tea.Model, tea.Cmd) {
	switch key {
	case "o":
		return m, m.openModal(modalOpen, "", "path or glob of images/PDFs (tab completes)")
	case "S":
		return m, m.openModal(modalSchema, m.schemaPath, "schema.json for field extraction (empty clears)")
	case "[":
		m.format = (m.format + len(formats) - 1) % len(formats)
		return m, nil
	case "]":
		m.format = (m.format + 1) % len(formats)
		return m, nil
	case "v":
		m.csvKind = (m.csvKind + 1) % len(doc.CSVKinds)
		if m.format != 4 {
			m.format = 4
		}
		return m, nil
	case "r":
		m.raw = !m.raw
		return m, nil
	case "R":
		if d := m.current(); d != nil && d.status != stRunning {
			d.status, d.res, d.err = stQueued, nil, nil
			return m, m.nextJob()
		}
	case "s":
		if d := m.current(); d != nil && d.res != nil {
			name := m.saveName(d)
			if err := os.WriteFile(name, []byte(m.output(d)), 0o644); err != nil {
				m.errMsg = err.Error()
			} else {
				m.status = "saved " + name
			}
		}
		return m, nil
	case "y":
		if d := m.current(); d != nil && d.res != nil {
			m.status = "copied " + formats[m.format].name + " to the clipboard"
			return m, tea.SetClipboard(m.output(d))
		}
		return m, nil
	case "x", "delete":
		if d := m.current(); d != nil && d.status != stRunning {
			m.docs = append(m.docs[:m.docSel], m.docs[m.docSel+1:]...)
			m.docSel = max(0, min(m.docSel, len(m.docs)-1))
		}
		return m, nil
	}
	if m.focusList {
		switch key {
		case "up", "k":
			m.docSel = max(0, m.docSel-1)
		case "down", "j":
			m.docSel = min(len(m.docs)-1, m.docSel+1)
		case "enter", "right", "l":
			m.focusList = false
		case "left", "h":
			m.format = (m.format + len(formats) - 1) % len(formats)
		}
		return m, nil
	}
	switch key {
	case "left", "h":
		m.format = (m.format + len(formats) - 1) % len(formats)
		return m, nil
	case "right", "l":
		m.format = (m.format + 1) % len(formats)
		return m, nil
	case "esc":
		m.focusList = true
		return m, nil
	}
	var cmd tea.Cmd
	m.view, cmd = m.view.Update(k)
	return m, cmd
}

func (m *model) keyModels(key string) (tea.Model, tea.Cmd) {
	switch key {
	case "up", "k":
		m.modelSel = max(0, m.modelSel-1)
	case "down", "j":
		m.modelSel = min(len(m.sets)-1, m.modelSel+1)
	case "x", "delete":
		if m.modelSel >= len(m.sets) || m.busy != "" {
			return m, nil
		}
		st := m.sets[m.modelSel]
		if st.Kind != "pack" || !st.Ready {
			m.status = "x removes a downloaded language pack; installed repos: ocrkit models rm <owner/repo>"
			return m, nil
		}
		if err := m.store.RemovePack(st.ID); err != nil {
			m.errMsg = err.Error()
			return m, nil
		}
		m.sets = m.store.Sets()
		m.status = st.Name + " removed; it downloads again when next used"
		return m, nil
	case "enter", "u", "d":
		if m.modelSel >= len(m.sets) {
			return m, nil
		}
		st := m.sets[m.modelSel]
		if !st.Compatible {
			m.errMsg = st.Name + ": " + strings.Join(st.Problems, "; ")
			return m, nil
		}
		if st.Ready || key == "u" {
			m.modelID = st.ID
			m.status = "model: " + st.Name + " (applies to newly opened documents; R re-runs)"
			return m, nil
		}
		if m.busy != "" {
			return m, nil
		}
		// a language pack that is not downloaded yet: fetch, then use it
		p, ok := models.LookupPack(st.ID)
		if !ok {
			return m, nil
		}
		m.busy = fmt.Sprintf("downloading %s (%.0f MB)", p.Name, p.SizeMB())
		return m, tea.Batch(m.spin.Tick, func() tea.Msg {
			for _, r := range p.Files() {
				if _, err := m.store.Fetch(r); err != nil {
					return pullDoneMsg{p.Name, err}
				}
			}
			return pullDoneMsg{p.Name, nil}
		})
	}
	return m, nil
}

func (m *model) loadFiles() tea.Cmd {
	if len(m.hits) == 0 {
		return nil
	}
	repo := m.hits[m.hitSel].ID
	if _, ok := m.files[repo]; ok {
		return nil
	}
	return func() tea.Msg {
		rev, f, err := models.RemoteFiles(repo, "", nil)
		return filesDoneMsg{repo, rev, f, err}
	}
}

func (m *model) keyHub(key string) (tea.Model, tea.Cmd) {
	switch key {
	case "/":
		return m, m.openModal(modalSearch, m.query, "search ONNX models, e.g. paddleocr")
	case "up", "k":
		m.hitSel = max(0, m.hitSel-1)
		return m, m.loadFiles()
	case "down", "j":
		m.hitSel = min(len(m.hits)-1, m.hitSel+1)
		return m, m.loadFiles()
	case "i":
		if m.busy != "" || len(m.hits) == 0 {
			return m, nil
		}
		repo := m.hits[m.hitSel].ID
		m.busy = "installing " + repo + " (onnx, txt, json, yml files)"
		return m, tea.Batch(m.spin.Tick, func() tea.Msg {
			in, err := m.store.Install(repo, "", nil, nil)
			return installDoneMsg{in, err}
		})
	}
	return m, nil
}

// ---------- helpers ----------

func (m *model) output(d *docEntry) string {
	switch m.format {
	case 0:
		return d.res.Markdown
	case 1:
		return d.res.Text
	case 2:
		b, _ := d.res.Document.JSON(true)
		return string(b)
	case 3:
		b, _ := json.MarshalIndent(d.res.Extraction, "", "  ")
		return string(b)
	default:
		b, err := doc.CSV(d.res.Document, d.res.Extraction, doc.CSVKinds[m.csvKind], -1)
		if err != nil {
			return err.Error()
		}
		return string(b)
	}
}

func (m *model) saveName(d *docEntry) string {
	base := strings.TrimSuffix(filepath.Base(d.path), filepath.Ext(d.path))
	if m.format == 4 {
		return base + "." + doc.CSVKinds[m.csvKind] + ".csv"
	}
	return base + formats[m.format].ext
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

// ---------- advanced settings ----------

type knob struct {
	label, help string
	get         func(*app.Settings) *float64
	geti        func(*app.Settings) *int
	gets        func(*app.Settings) *string // a choice among opts ("" = auto)
	opts        []string
	step        float64
	min, max    float64
}

var knobs = []knob{
	{label: "Detector size", help: "longest side fed to the detector; raise for small print", geti: func(s *app.Settings) *int { return &s.MaxSide }, step: 64, min: 320, max: 4096},
	{label: "Pixel threshold", help: "text-probability cut-off; lower finds faint text", get: func(s *app.Settings) *float64 { return &s.Thresh }, step: 0.05, min: 0.05, max: 0.95},
	{label: "Box threshold", help: "minimum box score; lower keeps more boxes", get: func(s *app.Settings) *float64 { return &s.BoxThresh }, step: 0.05, min: 0.05, max: 0.95},
	{label: "Box expansion", help: "grow boxes before cropping; raise if edge characters drop", get: func(s *app.Settings) *float64 { return &s.UnclipRatio }, step: 0.1, min: 1, max: 4},
	{label: "Min line confidence", help: "drop recognised lines below this", get: func(s *app.Settings) *float64 { return &s.MinConfidence }, step: 0.05, min: 0, max: 0.99},
	{label: "PDF resolution (DPI)", help: "resolution PDF pages are rendered at", geti: func(s *app.Settings) *int { return &s.DPI }, step: 25, min: 72, max: 600},
	{label: "Review below", help: "flag extracted fields under this confidence", get: func(s *app.Settings) *float64 { return &s.ReviewBelow }, step: 0.05, min: 0.1, max: 0.99},
	// model input: auto works these out; override when a model reads poorly
	{label: "Rec normalisation", help: "model input: pixel scaling for the recogniser (auto: config, convention or calibration)", gets: func(s *app.Settings) *string { return &s.RecNorm }, opts: app.AdapterChoices["rec_norm"]},
	{label: "Rec colour", help: "model input: channel order the recogniser expects", gets: func(s *app.Settings) *string { return &s.RecColor }, opts: app.AdapterChoices["rec_color"]},
	{label: "Rec resize", help: "model input: fixed-width models: keep aspect and pad, or stretch", gets: func(s *app.Settings) *string { return &s.RecResize }, opts: app.AdapterChoices["rec_resize"]},
	{label: "Word by word", help: "model input: split lines into words first (auto: when the model has no space character)", gets: func(s *app.Settings) *string { return &s.Words }, opts: app.AdapterChoices["words"]},
	{label: "CTC blank", help: "model output: which class means \"no character\" (auto: probed)", gets: func(s *app.Settings) *string { return &s.Blank }, opts: app.AdapterChoices["blank"]},
	{label: "Det normalisation", help: "model input: pixel scaling for the detector", gets: func(s *app.Settings) *string { return &s.DetNorm }, opts: app.AdapterChoices["det_norm"]},
	{label: "Det colour", help: "model input: channel order the detector expects", gets: func(s *app.Settings) *string { return &s.DetColor }, opts: app.AdapterChoices["det_color"]},
	{label: "Tables", help: "pleias: rebuild tables with Pleias-OCR's structure model (install PleIAs/Pleias-OCR -p rel2.onnx -p rel2_gemb.npy)", gets: func(s *app.Settings) *string { return &s.Layout }, opts: app.LayoutChoices},
}

// unset names a choice's empty value: "auto", or the first option.
func (k knob) unset() string {
	if slices.Contains(k.opts, "auto") {
		return "auto"
	}
	return k.opts[0]
}

func nz(s, def string) string {
	if s == "" {
		return def
	}
	return s
}

var presetOrder = []string{"fast", "balanced", "accurate"}

func (m *model) preset() string {
	for _, name := range presetOrder {
		if app.ResolvedPresets()[name] == m.settings {
			return name
		}
	}
	return "custom"
}

func (m *model) updateSettings(key string) (tea.Model, tea.Cmd) {
	k := knobs[m.setSel]
	adjust := func(dir float64) {
		if k.gets != nil {
			p := k.gets(&m.settings)
			i := max(0, slices.Index(k.opts, nz(*p, k.unset())))
			*p = k.opts[(i+len(k.opts)+int(dir))%len(k.opts)]
			if *p == k.unset() {
				*p = ""
			}
			return
		}
		if k.geti != nil {
			p := k.geti(&m.settings)
			*p = int(min(max(float64(*p)+dir*k.step, k.min), k.max))
		} else {
			p := k.get(&m.settings)
			*p = float64(int(min(max(*p+dir*k.step, k.min), k.max)*100+0.5)) / 100
		}
	}
	switch key {
	case "ctrl+c":
		return m, tea.Quit
	case "esc", "enter", "A", "q":
		m.settingsOpen = false
		m.status = "settings: " + m.preset() + " (R re-runs a document)"
	case "up", "k":
		m.setSel = (m.setSel + len(knobs) - 1) % len(knobs)
	case "down", "j":
		m.setSel = (m.setSel + 1) % len(knobs)
	case "left", "h", "-":
		adjust(-1)
	case "right", "l", "+", "=":
		adjust(1)
	case "p":
		next := 0
		for i, n := range presetOrder {
			if n == m.preset() {
				next = (i + 1) % len(presetOrder)
			}
		}
		m.settings = app.ResolvedPresets()[presetOrder[next]]
	case "r":
		m.settings = app.DefaultSettings()
	}
	return m, nil
}
