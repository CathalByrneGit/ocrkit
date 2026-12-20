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
      -model english           a language pack or an installed model (see: ocrkit models list)
      -o path                  output file, or directory when several inputs
      -schema file.json        fields to extract (extract command)
      -mdy                     parse ambiguous dates as month/day (default day/month)
      -det/-rec/-dict ref      override one part of the model: local path or hf:owner/repo/path
      -norm -color -resize -words -blank   override how the recogniser is fed (default auto)
      -dpi 200                 PDF rasterisation resolution (needs pdftoppm or mutool)
      -layout pleias           rebuild tables with Pleias-OCR's structure model
                               (install: ocrkit models install PleIAs/Pleias-OCR -p rel2.onnx -p rel2_gemb.npy)
      -preset fast|balanced|accurate   speed/accuracy trade-off
      -max-side 960 -box-thresh 0.6 -unclip 1.8 -min-conf 0.5   detector/recogniser tuning
      -review-below 0.8        flag extracted fields below this confidence

Apps:
  ocrkit tui [file]            terminal UI
  ocrkit serve [-addr 127.0.0.1:8080]   web app
  ocrkit mcp                   MCP server on stdio (tools: parse_document, extract_fields,
                               suggest_schema, list_models) for agents and assistants

Models:
  ocrkit models list                       models to use with -model: packs + installed
  ocrkit models info <model>               load a model and show how it is fed and read
  ocrkit models pull <lang>...             download language packs
  ocrkit models known                      Hugging Face models checked to read well
  ocrkit models search <query> [-all]      search Hugging Face for ONNX models
  ocrkit models files <owner/repo>         list a repo's files
  ocrkit models install <owner/repo> [-p '*.onnx'] [-rev main]
  ocrkit models check <file.onnx|hf:ref>   goonnx compatibility report
  ocrkit models rm <lang|owner/repo>      remove a downloaded pack or an installed repo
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
	fs.StringVar(&c.model, "model", "", "model: a language pack or an installed model (see: ocrkit models list)")
	fs.StringVar(&c.lang, "lang", "", "language pack (same as -model)")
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
		var inst []models.Set
		for _, st := range store.Sets() {
			if st.Kind != "pack" {
				inst = append(inst, st)
			}
		}
		if len(inst) > 0 {
			fmt.Fprintln(tw, "\nINSTALLED MODEL (-model)\tSTATUS\tSIZE\tDETECTOR · CHARACTERS")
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
		fmt.Fprintf(tw, "\ncache: %s\n", store.CacheDir())
	case "known":
		fmt.Fprintln(tw, "REPO\tKIND\tSIZE\tREAD RIGHT\tNOTE")
		for _, k := range models.KnownModels {
			kind, score := "reads text", k.Score
			switch k.Kind {
			case "detector":
				kind = "finds lines (-det)"
			case "layout":
				kind, score = "finds tables (-layout pleias)", "-"
			}
			note := k.Note
			if len(k.Patterns) > 0 {
				note += "; install with -p '" + strings.Join(k.Patterns, "' -p '") + "'"
			}
			fmt.Fprintf(tw, "%s\t%s\t%.0f MB\t%s\t%s\n", k.Repo, kind, k.SizeMB, score, note)
		}
		fmt.Fprintf(tw, "\nchecked %s.\ninstall: ocrkit models install <repo>\n", models.KnownChecked)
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
			return fmt.Errorf("usage: ocrkit models rm <lang|owner/repo>")
		}
		if _, ok := models.LookupPack(args[1]); ok {
			return store.RemovePack(args[1])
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
