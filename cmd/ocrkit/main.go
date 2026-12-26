// Command ocrkit: portable OCR toolkit (CLI, TUI and web app) built on the
// pure-Go goonnx runtime.
package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"text/tabwriter"
	"time"

	onnx "github.com/CathalByrneGit/goonnx"
	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/hub"
	"github.com/CathalByrneGit/ocrkit/mcp"
	"github.com/CathalByrneGit/ocrkit/models"
	"github.com/CathalByrneGit/ocrkit/tui"
	"github.com/CathalByrneGit/ocrkit/web"
)

var version = "0.1.0"

const usage = `ocrkit - portable OCR toolkit (pure Go, single binary)

Documents:
  ocrkit text    <file>...     plain text
  ocrkit md      <file>...     Markdown (headings, paragraphs, lists, tables)
  ocrkit json    <file>...     full structured JSON (pages, blocks, lines, words, boxes)
  ocrkit extract <file>...     key/values, entities, tables (+ -schema fields.json)
  ocrkit csv     <file>...     CSV export: -what tables|lines|kv|entities|fields|records  [-table N]
  ocrkit schema  <sample>      suggest an extraction schema from a sample document
      batch: ocrkit extract -schema s.json -jsonl -o out.jsonl docs/*.pdf
             ocrkit csv -what records -schema s.json -o out.csv docs/*.pdf  (one row per document)
      -model ppocr-v3-english  a model from ocrkit models list (the default; "english" also works)
      -o path                  output file, or directory when several inputs
      -schema file.json        fields to extract (extract command)
      -mdy                     parse ambiguous dates as month/day (default day/month)
      -det/-rec/-dict ref      override one part of the model: local path or hf:owner/repo/path
      -norm -color -resize -words -blank   override how the recogniser is fed (default auto)
      -dpi 150                 PDF rasterisation resolution (needs pdftoppm or mutool)
      -layout pleias           rebuild tables with Pleias-OCR's structure model (16 MB, downloads on first use)
      -preset fast|balanced|accurate   speed/accuracy trade-off
      -max-side 1280 -box-thresh 0.5 -unclip 1.5 -min-conf 0   detector/recogniser tuning
                               (reviewed models' defaults; see ocrkit text -h)
      -review-below 0.8        flag extracted fields below this confidence

Apps:
  ocrkit tui [file]            terminal UI
  ocrkit serve [-addr 127.0.0.1:8080]   web app
  ocrkit mcp                   MCP server on stdio (tools: parse_document, extract_fields,
                               suggest_schema, list_models) for agents and assistants

Models:
  ocrkit models list                       reviewed models, then other installed models
  ocrkit models update [ref]               fetch the model list from ocr-formulas (default main)
  ocrkit models pull <model>...            download models (they also download on first use)
  ocrkit models rm <model|owner/repo>      remove a downloaded model (or pleias-tables) or an installed repo
  ocrkit models info <model>               load a model and show its parts and how it is fed
  ocrkit models search <query> [-all]      search Hugging Face for ONNX models (not reviewed)
  ocrkit models files <owner/repo>         list a repo's files
  ocrkit models install <owner/repo> [-p '*.onnx'] [-rev main]
  ocrkit models check <file.onnx|hf:ref>   goonnx compatibility report
  ocrkit models vendor <lang> [dir]        copy a pack into models/assets (for -tags embedmodels)

Global flags (before the command): -offline  -models DIR  -threads N
`

type common struct {
	model, lang, out, schema, det, rec, dict string
	mdy                                      bool
	dpi                                      int
}

func main() {
	offline := flag.Bool("offline", false, "never download models")
	modelDir := flag.String("models", "", "model cache directory (default: "+models.DefaultDir()+")")
	threads := flag.Int("threads", 0, "CPU threads (default: all)")
	flag.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	flag.Parse()
	onnx.SetThreads(*threads)
	store := &models.Store{Dir: *modelDir, Offline: *offline, Log: os.Stderr}
	if err := store.LoadCatalogue(); err != nil {
		fmt.Fprintln(os.Stderr, "ocrkit: using the built-in model list:", err)
	}
	args := flag.Args()
	if len(args) == 0 {
		flag.Usage()
		os.Exit(2)
	}
	var err error
	switch cmd := args[0]; cmd {
	case "text", "md", "markdown", "json", "extract", "ocr", "csv", "schema":
		err = runDocs(store, cmd, args[1:])
	case "serve", "web":
		fs := flag.NewFlagSet("serve", flag.ExitOnError)
		addr := fs.String("addr", "127.0.0.1:8080", "listen address")
		fs.Parse(args[1:])
		err = web.Serve(*addr, store, version)
	case "tui":
		store.Log = nil
		err = tui.Run(store, args[1:]...)
	case "mcp":
		store.Log = nil // stdout carries the protocol
		err = mcp.Serve(store, version)
	case "models", "model":
		err = runModels(store, args[1:])
	case "version":
		fmt.Printf("ocrkit %s (goonnx %s, %s/%s, kernel %s, embedded models: %v, pdf: %s)\n",
			version, onnx.Version, runtime.GOOS, runtime.GOARCH, onnx.SIMD(), models.EmbeddedBuild, orNone(doc.PDFSupport()))
	case "help", "-h", "--help":
		flag.Usage()
	default:
		fmt.Fprintf(os.Stderr, "unknown command %q\n\n", cmd)
		flag.Usage()
		os.Exit(2)
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
}

func orNone(s string) string {
	if s == "" {
		return "none"
	}
	return s
}

// interleaved flags/positional args: Go's flag stops at the first positional.
func parseInterleaved(fs *flag.FlagSet, args []string) []string {
	var pos []string
	for len(args) > 0 {
		fs.Parse(args)
		args = fs.Args()
		if len(args) > 0 {
			pos = append(pos, args[0])
			args = args[1:]
		}
	}
	return pos
}

func runDocs(store *models.Store, cmd string, args []string) error {
	var c common
	fs := flag.NewFlagSet(cmd, flag.ExitOnError)
	fs.StringVar(&c.model, "model", "", "model: see ocrkit models list (default english)")
	fs.StringVar(&c.lang, "lang", "", "language pack (same as -model)")
	fs.StringVar(&c.out, "o", "", "output file or directory")
	fs.StringVar(&c.schema, "schema", "", "extraction schema (JSON)")
	fs.StringVar(&c.det, "det", "", "detection model ref")
	fs.StringVar(&c.rec, "rec", "", "recognition model ref")
	fs.StringVar(&c.dict, "dict", "", "recognition dictionary ref")
	fs.BoolVar(&c.mdy, "mdy", false, "month/day/year dates")
	fs.IntVar(&c.dpi, "dpi", 0, "PDF render DPI (default: the model's, 200 or 150)")
	what := fs.String("what", "tables", "csv: tables|lines|kv|entities|fields|records")
	preset := fs.String("preset", "", "settings preset: fast|balanced|accurate")
	var st app.Settings
	fs.IntVar(&st.MaxSide, "max-side", 0, "detector input size (default 960, or 1280 for paddle-page-v1 models; raise for small text)")
	fs.Float64Var(&st.BoxThresh, "box-thresh", 0, "minimum detection box score (default 0.6, or 0.5)")
	fs.Float64Var(&st.UnclipRatio, "unclip", 0, "box expansion ratio (default 1.8, or 1.5)")
	fs.Float64Var(&st.MinConfidence, "min-conf", 0, "drop lines below this recognition confidence (default 0.5, or keep all)")
	fs.Float64Var(&st.ReviewBelow, "review-below", 0, "flag extracted fields below this confidence (default 0.8, or the model's threshold)")
	fs.StringVar(&st.RecNorm, "norm", "", "recogniser input scaling: auto|paddle|imagenet|unit|raw")
	fs.StringVar(&st.RecColor, "color", "", "recogniser channel order: auto|rgb|bgr|gray")
	fs.StringVar(&st.RecResize, "resize", "", "fixed-width recognisers: auto|pad|stretch")
	fs.StringVar(&st.Words, "words", "", "read word by word: auto|on|off")
	fs.StringVar(&st.Blank, "blank", "", "CTC blank class: auto|first|last")
	fs.StringVar(&st.Layout, "layout", "", "tables: builtin|pleias")
	jsonl := fs.Bool("jsonl", false, "extract: write one JSON line per document (batch)")
	table := fs.Int("table", -1, "csv: export only table N (0-based)")
	files := parseInterleaved(fs, args)
	if len(files) == 0 {
		return fmt.Errorf("no input files")
	}
	if *preset != "" {
		p, ok := app.Presets[*preset]
		if !ok {
			return fmt.Errorf("unknown preset %q (fast, balanced, accurate)", *preset)
		}
		// Explicit flags win over the preset.
		for _, kv := range []struct {
			dst *int
			src int
		}{{&st.MaxSide, p.MaxSide}} {
			if *kv.dst == 0 {
				*kv.dst = kv.src
			}
		}
		for _, kv := range []struct{ dst, src *float64 }{{&st.BoxThresh, &p.BoxThresh}, {&st.UnclipRatio, &p.UnclipRatio}, {&st.MinConfidence, &p.MinConfidence}} {
			if *kv.dst == 0 {
				*kv.dst = *kv.src
			}
		}
		if p.DPI != 0 && c.dpi == 0 {
			c.dpi = p.DPI
		}
	}
	st.DPI = c.dpi
	var schema *doc.Schema
	if c.schema != "" {
		b, err := os.ReadFile(c.schema)
		if err != nil {
			return err
		}
		if schema, err = doc.ParseSchema(b); err != nil {
			return err
		}
		if cmd != "extract" && cmd != "ocr" && cmd != "csv" {
			cmd = "extract"
		}
	}
	ext := map[string]string{"text": ".txt", "md": ".md", "markdown": ".md", "json": ".json", "extract": ".extract.json", "ocr": ".txt", "csv": ".csv", "schema": ".schema.json"}[cmd]
	multi := len(files) > 1
	// Batch outputs: one stream for every document.
	batch := (cmd == "extract" && *jsonl) || (cmd == "csv" && *what == doc.CSVRecords)
	var records []doc.Record
	var stream *os.File = os.Stdout
	if batch && c.out != "" {
		f, err := os.Create(c.out)
		if err != nil {
			return err
		}
		defer f.Close()
		stream = f
	}
	if multi && c.out != "" && !batch {
		if err := os.MkdirAll(c.out, 0o755); err != nil {
			return err
		}
	}
	for _, f := range files {
		data, err := os.ReadFile(f)
		if err != nil {
			return err
		}
		start := time.Now()
		res, err := app.Process(store, app.Request{
			Data: data, Name: filepath.Base(f), Schema: schema, DayFirst: !c.mdy,
			Spec:     models.Spec{Model: c.model, Lang: c.lang, Det: c.det, Rec: c.rec, Dict: c.dict},
			Settings: &st,
			Progress: func(p, n int) {
				if n > 1 {
					fmt.Fprintf(os.Stderr, "\r%s: page %d/%d", f, p, n)
				}
			},
		})
		if err != nil {
			return fmt.Errorf("%s: %w", f, err)
		}
		fmt.Fprintf(os.Stderr, "\r%s: %s, %d lines in %v\n", f, pages(len(res.Document.Pages)), res.Document.LineCount(), time.Since(start).Round(time.Millisecond))
		if batch {
			rec := doc.NewRecord(f, res.Extraction)
			if *jsonl {
				b, _ := json.Marshal(rec)
				stream.Write(append(b, '\n'))
			} else {
				records = append(records, rec)
			}
			continue
		}
		var out []byte
		switch cmd {
		case "schema":
			out = doc.SchemaJSON(doc.SuggestSchema(res.Document, res.Extraction, !c.mdy))
		case "text", "ocr":
			out = []byte(res.Text)
		case "md", "markdown":
			out = []byte(res.Markdown)
		case "json":
			out, _ = res.Document.JSON(true)
			out = append(out, '\n')
		case "extract":
			out, _ = json.MarshalIndent(res.Extraction, "", "  ")
			out = append(out, '\n')
		case "csv":
			if out, err = doc.CSV(res.Document, res.Extraction, *what, *table); err != nil {
				return fmt.Errorf("%s: %w", f, err)
			}
		}
		switch {
		case c.out == "":
			if multi {
				fmt.Printf("==> %s <==\n", f)
			}
			os.Stdout.Write(out)
		case multi:
			p := filepath.Join(c.out, strings.TrimSuffix(filepath.Base(f), filepath.Ext(f))+ext)
			if err := os.WriteFile(p, out, 0o644); err != nil {
				return err
			}
		default:
			if err := os.WriteFile(c.out, out, 0o644); err != nil {
				return err
			}
		}
	}
	if records != nil {
		b, err := doc.RecordsCSV(records)
		if err != nil {
			return err
		}
		stream.Write(b)
	}
	return nil
}

func runModels(store *models.Store, args []string) error {
	if len(args) == 0 {
		args = []string{"list"}
	}
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	defer tw.Flush()
	switch args[0] {
	case "known":
		fmt.Fprintln(os.Stderr, "'models known' is now 'models list'")
		fallthrough
	case "list", "ls":
		fmt.Fprintln(tw, "MODEL (-model)\tNAME\tLANGUAGES\tSIZE\tREAD RIGHT\tSTATUS")
		for _, e := range models.Catalogue() {
			st := "not downloaded"
			if ok, where := store.ModelReady(e.ID); ok {
				st = map[string]string{"cache": "downloaded", "embedded": "built in"}[where]
			}
			score := e.Score
			if strings.HasPrefix(score, "not scored") {
				score = "-"
			}
			fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%s\t%s\n", e.ID, e.Name(), e.Languages, sizeOrDash(e.Size()), score, st)
		}
		var inst []models.Set
		for _, st := range store.Sets() {
			if st.Kind != "catalogue" {
				inst = append(inst, st)
			}
		}
		if len(inst) > 0 {
			fmt.Fprintln(tw, "\nOTHER MODELS (not reviewed)\tSTATUS\tSIZE\tDETECTOR · CHARACTERS")
			for _, st := range inst {
				status := "ready"
				if !st.Compatible {
					status = "unsupported"
				}
				chars := "from model metadata"
				if st.Dict != "" {
					chars = strings.TrimPrefix(st.Dict, "hf:"+st.Repo+"/")
				} else if st.Config != "" {
					chars = strings.TrimPrefix(st.Config, "hf:"+st.Repo+"/")
				}
				fmt.Fprintf(tw, "%s\t%s\t%s\t%s · %s\n", st.ID, status, sizeOrDash(st.Size), st.DetNote, chars)
				for _, p := range st.Problems {
					fmt.Fprintf(tw, "  └ %s\n", p)
				}
			}
		}
		fmt.Fprintln(tw, "\nOTHER READERS (-model)\tREADS")
		for _, r := range models.Readers {
			fmt.Fprintf(tw, "%s\t%s\n", r.ID, r.About)
		}
		if ok, _ := store.ModelReady(models.TablesID); ok {
			fmt.Fprintf(tw, "\ntables: Pleias tables (-layout pleias) downloaded, 16 MB; remove with ocrkit models rm %s\n", models.TablesID)
		}
		fmt.Fprintf(tw, "\nreviewed: runs fully in ocrkit; READ RIGHT is strings read right on two test invoices (see docs/guide.md)\nmodel list: %s (ocrkit models update fetches the latest)\ncache: %s\n", models.CatalogueSource(), store.CacheDir())
	case "update":
		ref := ""
		if len(args) > 1 {
			ref = args[1]
		}
		sha, err := store.UpdateCatalogue(ref)
		if err != nil {
			return err
		}
		fmt.Fprintf(tw, "model list updated to ocr-formulas %s: %d models offered\n", sha[:12], len(models.Catalogue()))
	case "info":
		if len(args) < 2 {
			return fmt.Errorf("usage: ocrkit models info <model>")
		}
		sp := models.Spec{Model: args[1]}
		det, rec, dict := store.Describe(sp)
		if rec == "" {
			_, err := store.Resolve(sp)
			return err
		}
		eng, err := store.Engine(sp)
		if err != nil {
			return err
		}
		info := eng.Info()
		fmt.Fprintf(tw, "detector\t%s\n\t%s, %s, %s\n", det, info.Det.Input, info.Det.Norm, info.Det.Color)
		fmt.Fprintf(tw, "recogniser\t%s\n\tinput %s · output %s\n", rec, info.Rec.Input, info.Rec.Output)
		fmt.Fprintf(tw, "characters\t%d from %s %s\n", info.Rec.Chars, info.Rec.Vocab, dict)
		fmt.Fprintf(tw, "feeding\t%s · %s · resize %s · CTC blank %s", info.Rec.Norm, info.Rec.Color, info.Rec.Resize, info.Rec.Blank)
		if info.Rec.Softmax {
			fmt.Fprint(tw, " · logits")
		}
		if info.Rec.Words {
			fmt.Fprint(tw, " · word by word")
		}
		fmt.Fprintln(tw)
		if info.Rec.Calibrated != "" {
			fmt.Fprintf(tw, "calibrated\t%s\n", info.Rec.Calibrated)
		}
	case "pull":
		fs := flag.NewFlagSet("pull", flag.ContinueOnError)
		accept := fs.Bool("accept-license", false, "accept the licence of a model that has its own terms")
		if err := fs.Parse(args[1:]); err != nil {
			return err
		}
		ids := fs.Args()
		if len(ids) == 0 {
			ids = []string{models.DefaultModel}
		}
		for _, id := range ids {
			if *accept && id == models.OcriaID {
				if err := store.AcceptLicense(id); err != nil {
					return err
				}
			}
			if err := store.PullModel(id); err != nil {
				return err
			}
			name := id
			if e, ok := models.LookupEntry(id); ok {
				name = e.Name()
			}
			fmt.Printf("%s: ready\n", name)
		}
	case "search":
		fs := flag.NewFlagSet("search", flag.ExitOnError)
		all := fs.Bool("all", false, "include non-ONNX repositories")
		limit := fs.Int("n", 25, "max results")
		q := strings.Join(parseInterleaved(fs, args[1:]), " ")
		res, err := hub.Search(q, !*all, *limit)
		if err != nil {
			return err
		}
		fmt.Fprintln(tw, "REPO\tDOWNLOADS\tLIKES\tSIZE\tTASK\tUPDATED\tURL")
		for _, m := range res {
			fmt.Fprintf(tw, "%s\t%d\t%d\t%s\t%s\t%s\t%s\n", m.ID, m.Downloads, m.Likes, sizeOrDash(m.UsedStorage), m.PipelineTag, m.LastMod.Format("2006-01-02"), m.URL)
		}
	case "files":
		if len(args) < 2 {
			return fmt.Errorf("usage: ocrkit models files <owner/repo>")
		}
		sha, files, err := models.RemoteFiles(args[1], "", nil)
		if err != nil {
			return err
		}
		fmt.Fprintf(tw, "revision %s\n", sha)
		for _, f := range files {
			fmt.Fprintf(tw, "%s\t%.1f MB\n", f.Path, float64(f.Size)/1e6)
		}
	case "install", "add":
		fs := flag.NewFlagSet("install", flag.ExitOnError)
		var pats multiFlag
		fs.Var(&pats, "p", "file glob to install (repeatable; default *.onnx *.txt *.json *.yml)")
		rev := fs.String("rev", "", "revision (branch, tag or commit)")
		pos := parseInterleaved(fs, args[1:])
		if len(pos) != 1 {
			return fmt.Errorf("usage: ocrkit models install <owner/repo> [-p glob]")
		}
		in, err := store.Install(pos[0], *rev, pats, nil)
		if err != nil {
			return err
		}
		fmt.Printf("installed %s@%.7s (%d files)\n", in.Repo, in.Revision, len(in.Files))
		for _, m := range in.Models {
			status := "compatible with goonnx"
			if !m.Compatible {
				status = "NOT compatible: " + strings.Join(m.Unsupported, ", ")
			}
			fmt.Printf("  %s: %s\n    in: %s\n    out: %s\n", m.Path, status, strings.Join(m.Inputs, " "), strings.Join(m.Outputs, " "))
			fmt.Printf("    ref: hf:%s/%s\n", in.Repo, m.Path)
		}
		fmt.Println("not reviewed: results may vary; reviewed models: ocrkit models list")
	case "check":
		if len(args) < 2 {
			return fmt.Errorf("usage: ocrkit models check <file|hf:ref>")
		}
		ref, err := models.ParseRef(args[1])
		if err != nil {
			return err
		}
		b, err := store.Fetch(ref)
		if err != nil {
			return err
		}
		mi, err := onnx.Inspect(b)
		if err != nil {
			return err
		}
		for _, in := range mi.Inputs {
			fmt.Printf("input  %s %s %s\n", in.Name, onnx.ElemTypeName(in.ElemType), in.ShapeString())
		}
		for _, o := range mi.Outputs {
			fmt.Printf("output %s %s %s\n", o.Name, onnx.ElemTypeName(o.ElemType), o.ShapeString())
		}
		if mi.Supported() {
			fmt.Println("compatible: yes")
		} else {
			fmt.Println("compatible: no, unsupported:", strings.Join(mi.Unsupported, ", "))
		}
	case "vendor":
		if len(args) < 2 {
			return fmt.Errorf("usage: ocrkit models vendor <lang> [dir]")
		}
		dir := "models/assets"
		if len(args) > 2 {
			dir = args[2]
		}
		p, ok := models.LookupPack(args[1])
		if !ok {
			return fmt.Errorf("unknown language pack %q", args[1])
		}
		for _, r := range p.Files() {
			b, err := store.Fetch(r)
			if err != nil {
				return err
			}
			dst := filepath.Join(dir, filepath.FromSlash(r.Repo), filepath.FromSlash(r.Path))
			if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
				return err
			}
			if err := os.WriteFile(dst, b, 0o644); err != nil {
				return err
			}
			fmt.Println("vendored", dst)
		}
	case "rm", "remove":
		if len(args) < 2 {
			return fmt.Errorf("usage: ocrkit models rm <model|owner/repo>")
		}
		if _, ok := models.LookupEntry(args[1]); ok || args[1] == models.TablesID {
			return store.RemoveModel(args[1])
		}
		return store.Remove(args[1])
	default:
		return fmt.Errorf("unknown models command %q", args[0])
	}
	return nil
}

type multiFlag []string

func (m *multiFlag) String() string     { return strings.Join(*m, ",") }
func (m *multiFlag) Set(s string) error { *m = append(*m, s); return nil }

func sizeOrDash(n int64) string {
	switch {
	case n <= 0:
		return "-"
	case n >= 1e9:
		return fmt.Sprintf("%.1f GB", float64(n)/1e9)
	case n >= 1e6:
		return fmt.Sprintf("%.0f MB", float64(n)/1e6)
	}
	return fmt.Sprintf("%d kB", (n+500)/1000)
}

// pages: "1 page", "3 pages".
func pages(n int) string {
	if n == 1 {
		return "1 page"
	}
	return fmt.Sprintf("%d pages", n)
}
