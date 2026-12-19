// Package web serves the ocrkit browser UI and JSON API.
package web

import (
	"embed"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"io/fs"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/hub"
	"github.com/CathalByrneGit/ocrkit/models"
	"github.com/CathalByrneGit/ocrkit/ocr"
)

//go:embed static
var static embed.FS

const maxUpload = 64 << 20

type server struct {
	store   *models.Store
	version string
	mu      sync.Mutex // serialises model installs
}

// Handler returns the HTTP handler (UI + API).
func Handler(store *models.Store, version string) http.Handler {
	s := &server{store: store, version: version}
	mux := http.NewServeMux()
	sub, _ := fs.Sub(static, "static")
	mux.Handle("GET /", http.FileServerFS(sub))
	mux.HandleFunc("GET /api/info", s.info)
	mux.HandleFunc("POST /api/process", s.process)
	mux.HandleFunc("GET /api/models", s.listModels)
	mux.HandleFunc("POST /api/models/pull", s.pull)
	mux.HandleFunc("DELETE /api/models/pack", s.removePack)
	mux.HandleFunc("POST /api/records.csv", s.recordsCSV)
	mux.HandleFunc("GET /api/hub/search", s.search)
	mux.HandleFunc("GET /api/hub/files", s.files)
	mux.HandleFunc("POST /api/hub/install", s.install)
	mux.HandleFunc("DELETE /api/hub/installed", s.remove)
	return logRequests(mux)
}

// Serve starts the web server.
func Serve(addr string, store *models.Store, version string) error {
	log.Printf("ocrkit web UI on http://%s", addr)
	srv := &http.Server{Addr: addr, Handler: Handler(store, version), ReadHeaderTimeout: 10 * time.Second}
	return srv.ListenAndServe()
}

func logRequests(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		h.ServeHTTP(w, r)
		if strings.HasPrefix(r.URL.Path, "/api/") {
			log.Printf("%s %s %v", r.Method, r.URL.Path, time.Since(start).Round(time.Millisecond))
		}
	})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, code int, err error) {
	writeJSON(w, code, map[string]string{"error": err.Error()})
}

func (s *server) info(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, 200, map[string]any{
		"version": s.version, "goonnx": onnx.Version, "kernel": onnx.SIMD(),
		"pdf": doc.PDFSupport(), "embedded": models.EmbeddedBuild, "offline": s.store.Offline,
		"csv_kinds": doc.CSVKinds, "hub_url": hub.Endpoint(),
		"settings": app.DefaultSettings(), "presets": app.ResolvedPresets(), "adapter_choices": app.AdapterChoices,
	})
}

type pageView struct {
	Width   int        `json:"width"`
	Height  int        `json:"height"`
	Preview string     `json:"preview"` // data URL
	Lines   []ocr.Line `json:"lines"`
}

func (s *server) process(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxUpload)
	if err := r.ParseMultipartForm(maxUpload); err != nil {
		fail(w, 400, fmt.Errorf("upload: %w", err))
		return
	}
	f, hdr, err := r.FormFile("file")
	if err != nil {
		fail(w, 400, fmt.Errorf("missing file"))
		return
	}
	defer f.Close()
	data, err := io.ReadAll(f)
	if err != nil {
		fail(w, 400, err)
		return
	}
	var schema *doc.Schema
	if sc := strings.TrimSpace(r.FormValue("schema")); sc != "" {
		if schema, err = doc.ParseSchema([]byte(sc)); err != nil {
			fail(w, 400, err)
			return
		}
	}
	var settings *app.Settings
	if js := strings.TrimSpace(r.FormValue("settings")); js != "" {
		settings = new(app.Settings)
		if err := json.Unmarshal([]byte(js), settings); err != nil {
			fail(w, 400, fmt.Errorf("settings: %w", err))
			return
		}
	}
	spec := models.Spec{Model: r.FormValue("model"), Lang: r.FormValue("lang"), Det: r.FormValue("det"), Rec: r.FormValue("rec"), Dict: r.FormValue("dict")}
	res, err := app.Process(s.store, app.Request{
		Data: data, Name: hdr.Filename, Schema: schema, DayFirst: r.FormValue("mdy") != "1", Settings: settings, Spec: spec,
	})
	if err != nil {
		fail(w, 422, err)
		return
	}
	csvs := map[string]string{}
	for _, k := range doc.CSVKinds {
		if b, err := doc.CSV(res.Document, res.Extraction, k, -1); err == nil {
			csvs[k] = string(b)
		}
	}
	var pages []pageView
	for i, img := range res.Pages {
		rgb := ocr.FromImage(img)
		scale := 1.0
		if m := max(rgb.W, rgb.H); m > 1600 {
			scale = 1600 / float64(m)
			rgb = rgb.Resize(int(float64(rgb.W)*scale), int(float64(rgb.H)*scale))
		}
		jpg, _ := doc.EncodeJPEG(rgb.ToImage(), 82)
		p := res.Document.Pages[i]
		pages = append(pages, pageView{Width: p.Width, Height: p.Height, Lines: p.Lines,
			Preview: "data:image/jpeg;base64," + base64.StdEncoding.EncodeToString(jpg)})
	}
	js, _ := res.Document.JSON(true)
	det, rec, dict := s.store.Describe(spec)
	writeJSON(w, 200, map[string]any{
		"models":           map[string]string{"det": det, "rec": rec, "dict": dict},
		"model_info":       res.Model,
		"settings":         res.Settings,
		"suggested_schema": string(doc.SchemaJSON(doc.SuggestSchema(res.Document, res.Extraction, r.FormValue("mdy") != "1"))),
		"name":             hdr.Filename, "elapsed_ms": res.Elapsed.Milliseconds(),
		"markdown": res.Markdown, "text": res.Text, "json": string(js),
		"extraction": res.Extraction, "csv": csvs, "pages": pages,
		"record": doc.NewRecord(hdr.Filename, res.Extraction),
	})
}

func (s *server) listModels(w http.ResponseWriter, r *http.Request) {
	type packView struct {
		Name, Covers, Status string
		SizeMB               float64
	}
	var ps []packView
	for _, p := range models.Packs() {
		st := ""
		if ok, where := s.store.PackStatus(p.Name); ok {
			st = where
		}
		ps = append(ps, packView{p.Name, p.Covers, st, p.SizeMB()})
	}
	writeJSON(w, 200, map[string]any{"packs": ps, "installed": s.store.List(), "choices": s.store.Choices(), "sets": s.store.Sets(), "dir": s.store.CacheDir(),
		"known": models.KnownModels, "known_checked": models.KnownChecked})
}

func (s *server) pull(w http.ResponseWriter, r *http.Request) {
	var req struct{ Lang string }
	json.NewDecoder(r.Body).Decode(&req)
	p, ok := models.LookupPack(req.Lang)
	if !ok {
		fail(w, 404, fmt.Errorf("unknown pack %q", req.Lang))
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, ref := range p.Files() {
		if _, err := s.store.Fetch(ref); err != nil {
			fail(w, 502, err)
			return
		}
	}
	writeJSON(w, 200, map[string]string{"status": "ok"})
}

// recordsCSV turns the records of a batch (one per document, as /api/process
// returns them) into the CSV that 'ocrkit csv -what records' writes.
func (s *server) recordsCSV(w http.ResponseWriter, r *http.Request) {
	r.Body = http.MaxBytesReader(w, r.Body, maxUpload)
	var recs []doc.Record
	if err := json.NewDecoder(r.Body).Decode(&recs); err != nil {
		fail(w, 400, fmt.Errorf("records: %w", err))
		return
	}
	b, err := doc.RecordsCSV(recs)
	if err != nil {
		fail(w, 500, err)
		return
	}
	w.Header().Set("Content-Type", "text/csv; charset=utf-8")
	w.Write(b)
}

func (s *server) removePack(w http.ResponseWriter, r *http.Request) {
	lang := r.URL.Query().Get("lang")
	if _, ok := models.LookupPack(lang); !ok {
		fail(w, 404, fmt.Errorf("unknown pack %q", lang))
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if err := s.store.RemovePack(lang); err != nil {
		fail(w, 409, err)
		return
	}
	writeJSON(w, 200, map[string]string{"status": "removed"})
}

func (s *server) search(w http.ResponseWriter, r *http.Request) {
	res, err := hub.Search(r.URL.Query().Get("q"), r.URL.Query().Get("all") != "1", 30)
	if err != nil {
		fail(w, 502, err)
		return
	}
	writeJSON(w, 200, res)
}

func (s *server) files(w http.ResponseWriter, r *http.Request) {
	repo := r.URL.Query().Get("repo")
	sha, files, err := models.RemoteFiles(repo, "", nil)
	if err != nil {
		fail(w, 502, err)
		return
	}
	writeJSON(w, 200, map[string]any{"revision": sha, "files": files, "url": hub.RepoURL(repo)})
}

func (s *server) install(w http.ResponseWriter, r *http.Request) {
	var req struct {
		Repo     string   `json:"repo"`
		Patterns []string `json:"patterns"`
	}
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Repo == "" {
		fail(w, 400, fmt.Errorf("want {repo, patterns}"))
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	in, err := s.store.Install(req.Repo, "", req.Patterns, nil)
	if err != nil {
		fail(w, 502, err)
		return
	}
	writeJSON(w, 200, in)
}

func (s *server) remove(w http.ResponseWriter, r *http.Request) {
	if err := s.store.Remove(r.URL.Query().Get("repo")); err != nil {
		fail(w, 404, err)
		return
	}
	writeJSON(w, 200, map[string]string{"status": "removed"})
}
