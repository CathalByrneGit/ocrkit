// Package app wires model resolution, OCR, layout and extraction together;
// it is shared by the CLI, TUI and web server.
package app

import (
	"fmt"
	"image"
	"time"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/layout/pleias"
	"github.com/CathalByrneGit/ocrkit/models"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

// Request describes one document to process.
type Request struct {
	Data     []byte // image or PDF bytes
	Name     string
	Spec     models.Spec
	Schema   *doc.Schema // optional: schema-driven JSON extraction
	DayFirst bool
	// Settings, if set, override OCR and extraction settings for this run.
	Settings *Settings
	// Progress, if set, is called after each page.
	Progress func(page, total int)
}

// Result bundles every output format.
type Result struct {
	Document   *doc.Document   `json:"document"`
	Markdown   string          `json:"markdown"`
	Text       string          `json:"text"`
	Extraction *doc.Extraction `json:"extraction"`
	Elapsed    time.Duration   `json:"elapsed_ns"`
	Settings   Settings        `json:"settings"` // effective settings
	Model      ocr.ModelInfo   `json:"model"`    // how each model was fed and read
	Pages      []image.Image   `json:"-"`
}

// Process runs the full pipeline.
func Process(store *models.Store, req Request) (*Result, error) {
	start := time.Now()
	if r, ok := models.LookupPleiasReader(req.Spec.Model); ok {
		return processPleias(store, req, r, start)
	}
	var tables *pleias.Model
	if req.Settings.withDefaults().Layout == "pleias" { // before any OCR, so a missing model fails fast
		var err error
		if tables, err = store.TableModel(); err != nil {
			return nil, err
		}
	}
	eng, err := store.Engine(req.Spec)
	if err != nil {
		return nil, err
	}
	var review float64
	if r, err := store.Resolve(req.Spec); err == nil {
		if e, ok := models.LookupEntry(r.Set); ok {
			review = e.Thresholds["default"]
		}
	}
	st := req.Settings.forModel(PipelineDefaults(eng.Pipeline(), review))
	if eng, err = eng.WithOptions(st.ocrOptions()); err != nil {
		return nil, err
	}
	pages, err := doc.DecodeDPI(req.Data, st.DPI)
	if err != nil {
		return nil, err
	}
	results := make([]*ocr.Result, len(pages))
	for i, p := range pages {
		r, err := eng.Process(p)
		if err != nil {
			return nil, fmt.Errorf("page %d: %w", i+1, err)
		}
		results[i] = r
		if req.Progress != nil {
			req.Progress(i+1, len(pages))
		}
	}
	d := doc.Analyze(results)
	d.Source = req.Name
	if tables != nil {
		for i := range d.Pages {
			tb, err := tables.Tables(pages[i], results[i].Lines)
			if err != nil {
				return nil, fmt.Errorf("page %d: %w", i+1, err)
			}
			doc.MergeTables(&d.Pages[i], tb)
		}
	}
	r := finish(d, req, st, pages, start)
	r.Model = eng.Info()
	return r, nil
}

// finish extracts from a read document and renders it.
func finish(d *doc.Document, req Request, st Settings, pages []image.Image, start time.Time) *Result {
	opt := doc.DefaultExtractOptions()
	opt.DayFirst = req.DayFirst
	opt.ReviewBelow = st.ReviewBelow
	return &Result{
		Document:   d,
		Markdown:   d.Markdown(),
		Text:       d.Text(),
		Extraction: doc.Extract(d, req.Schema, opt),
		Elapsed:    time.Since(start),
		Settings:   st,
		Pages:      pages,
	}
}
