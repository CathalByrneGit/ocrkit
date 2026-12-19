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

	onnx "github.com/ocrkit/goonnx"
	"github.com/ocrkit/ocrkit/app"
	"github.com/ocrkit/ocrkit/doc"
	"github.com/ocrkit/ocrkit/hub"
	"github.com/ocrkit/ocrkit/mcp"
	"github.com/ocrkit/ocrkit/models"
	"github.com/ocrkit/ocrkit/tui"
	"github.com/ocrkit/ocrkit/web"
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
      -lang english            language pack (see: ocrkit models list)
      -o path                  output file, or directory when several inputs
      -schema file.json        fields to extract (extract command)
      -mdy                     parse ambiguous dates as month/day (default day/month)
      -det/-rec/-dict ref      custom models: local path or hf:owner/repo/path
      -dpi 200                 PDF rasterisation resolution (needs pdftoppm or mutool)
      -preset fast|balanced|accurate   speed/accuracy trade-off
      -max-side 960 -box-thresh 0.6 -unclip 1.8 -min-conf 0.5   detector/recogniser tuning
      -review-below 0.8        flag extracted fields below this confidence

Apps:
  ocrkit tui [file]            terminal UI
  ocrkit serve [-addr 127.0.0.1:8080]   web app
  ocrkit mcp                   MCP server on stdio (tools: parse_document, extract_fields,
                               suggest_schema, list_models) for agents and assistants

Models:
  ocrkit models list                       language packs + installed Hub repos
  ocrkit models pull <lang>...             download language packs
  ocrkit models search <query> [-all]      search Hugging Face for ONNX models
  ocrkit models files <owner/repo>         list a repo's files
  ocrkit models install <owner/repo> [-p '*.onnx'] [-rev main]
  ocrkit models check <file.onnx|hf:ref>   goonnx compatibility report
  ocrkit models rm <owner/repo>
  ocrkit models vendor <lang> [dir]        copy a pack into models/assets (for -tags embedmodels)

Global flags (before the command): -offline  -models DIR  -threads N
`

type common struct {
	lang, out, schema, det, rec, dict string
	mdy                               bool
	dpi                               int
}

func main() {
	offline := flag.Bool("offline", false, "never download models")
	modelDir := flag.String("models", "", "model cache directory (default: "+models.DefaultDir()+")")
	threads := flag.Int("threads", 0, "CPU threads (default: all)")
	flag.Usage = func() { fmt.Fprint(os.Stderr, usage) }
	flag.Parse()
	onnx.SetThreads(*threads)
	store := &models.Store{Dir: *modelDir, Offline: *offline, Log: os.Stderr}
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
	fs.StringVar(&c.lang, "lang", "english", "language pack")
	fs.StringVar(&c.out, "o", "", "output file or directory")
	fs.StringVar(&c.schema, "schema", "", "extraction schema (JSON)")
	fs.StringVar(&c.det, "det", "", "detection model ref")
	fs.StringVar(&c.rec, "rec", "", "recognition model ref")
	fs.StringVar(&c.dict, "dict", "", "recognition dictionary ref")
	fs.BoolVar(&c.mdy, "mdy", false, "month/day/year dates")
	fs.IntVar(&c.dpi, "dpi", 200, "PDF render DPI")
	what := fs.String("what", "tables", "csv: tables|lines|kv|entities|fields|records")
	preset := fs.String("preset", "", "settings preset: fast|balanced|accurate")
	var st app.Settings
	fs.IntVar(&st.MaxSide, "max-side", 0, "detector input size (default 960; raise for small text)")
	fs.Float64Var(&st.BoxThresh, "box-thresh", 0, "minimum detection box score (default 0.6)")
	fs.Float64Var(&st.UnclipRatio, "unclip", 0, "box expansion ratio (default 1.8)")
	fs.Float64Var(&st.MinConfidence, "min-conf", 0, "drop lines below this recognition confidence (default 0.5)")
	fs.Float64Var(&st.ReviewBelow, "review-below", 0, "flag extracted fields below this confidence (default 0.8)")
	jsonl := fs.Bool("jsonl", false, "extract: write one JSON line per document (batch)")
	table := fs.Int("table", -1, "csv: export only table N (0-based)")
	files := parseInterleaved(fs, args)
	if len(files) == 0 {
		return fmt.Errorf("no input files")
	}
	doc.PDFDPI = c.dpi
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
		if p.DPI != 0 && !flagSet(fs, "dpi") {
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
			Spec:     models.Spec{Lang: c.lang, Det: c.det, Rec: c.rec, Dict: c.dict},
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
		fmt.Fprintf(os.Stderr, "\r%s: %d page(s), %d lines in %v\n", f, len(res.Document.Pages), res.Document.LineCount(), time.Since(start).Round(time.Millisecond))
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

func flagSet(fs *flag.FlagSet, name string) bool {
	set := false
	fs.Visit(func(f *flag.Flag) { set = set || f.Name == name })
	return set
}

func runModels(store *models.Store, args []string) error {
	if len(args) == 0 {
		args = []string{"list"}
	}
	tw := tabwriter.NewWriter(os.Stdout, 0, 2, 2, ' ', 0)
	defer tw.Flush()
	switch args[0] {
	case "list", "ls":
		fmt.Fprintln(tw, "LANGUAGE PACK\tSTATUS\tSIZE\tCOVERS")
		for _, p := range models.Packs() {
			st := "not downloaded"
			if ok, where := store.PackStatus(p.Name); ok {
				st = where
			}
			fmt.Fprintf(tw, "%s\t%s\t%.0f MB\t%s\n", p.Name, st, p.SizeMB(), p.Covers)
		}
		if inst := store.List(); len(inst) > 0 {
			fmt.Fprintln(tw, "\nINSTALLED REPO\tREVISION\tFILES\tONNX MODELS")
			for _, in := range inst {
				var ms []string
				for _, m := range in.Models {
					mark := "ok"
					if !m.Compatible {
						mark = "unsupported: " + strings.Join(m.Unsupported, ",")
					}
					ms = append(ms, fmt.Sprintf("%s (%s)", m.Path, mark))
				}
				fmt.Fprintf(tw, "%s\t%.7s\t%d\t%s\n", in.Repo, in.Revision, len(in.Files), strings.Join(ms, "; "))
			}
		}
		fmt.Fprintf(tw, "\ncache: %s\n", models.DefaultDir())
	case "pull":
		langs := args[1:]
		if len(langs) == 0 {
			langs = []string{"english"}
		}
		for _, l := range langs {
			p, ok := models.LookupPack(l)
			if !ok {
				return fmt.Errorf("unknown language pack %q", l)
			}
			for _, r := range p.Files() {
				if _, err := store.Fetch(r); err != nil {
					return err
				}
			}
			fmt.Printf("%s: ready\n", l)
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
			return fmt.Errorf("usage: ocrkit models rm <owner/repo>")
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
