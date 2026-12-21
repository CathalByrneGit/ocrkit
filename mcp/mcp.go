// Package mcp serves ocrkit as a Model Context Protocol server over stdio,
// so coding agents and assistants can parse documents and extract fields
// locally.
package mcp

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/models"
)

const protocolVersion = "2025-06-18"

type request struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method"`
	Params  json.RawMessage `json:"params,omitempty"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type response struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  any             `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type tool struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	InputSchema map[string]any `json:"inputSchema"`
}

func obj(props map[string]any, required ...string) map[string]any {
	return map[string]any{"type": "object", "properties": props, "required": required}
}

var (
	pathProp     = map[string]any{"type": "string", "description": "Path to an image (PNG, JPEG, TIFF, BMP, WebP) or PDF on this machine"}
	langProp     = map[string]any{"type": "string", "description": "OCR model id from list_models (default english); reviewed models first, e.g. english, latin, ppocr-v6-small"}
	presetProp   = map[string]any{"type": "string", "enum": []string{"fast", "balanced", "accurate"}, "description": "Speed/accuracy preset (default balanced)"}
	settingsProp = map[string]any{"type": "object", "description": "Optional overrides: max_side, thresh, box_thresh, unclip_ratio, min_confidence, dpi, review_below"}
)

var tools = []tool{
	{Name: "parse_document", Description: "OCR a local image or PDF and return Markdown (headings, paragraphs, lists, tables in reading order), plain text, or structured JSON with line boxes and confidences.",
		InputSchema: obj(map[string]any{"path": pathProp, "format": map[string]any{"type": "string", "enum": []string{"markdown", "text", "json"}, "description": "Output format (default markdown)"}, "model": langProp, "preset": presetProp, "settings": settingsProp}, "path")},
	{Name: "extract_fields", Description: "Extract fields from a local image or PDF with a schema. Every value comes with a citation (page, bounding box, source line), a confidence, and a review flag when the confidence is low. Without a schema, returns key/value pairs, entities (dates, money, emails, phones, URLs, IBANs) and tables.",
		InputSchema: obj(map[string]any{"path": pathProp, "schema": map[string]any{"type": "object", "description": `Fields to extract, nested to any depth: {"total": "money", "bill_to": {"name": "string", "email": "email"}, "lines": {"type": "array", "items": {"sku": "string", "qty": "integer"}}}, {"fields": {...}} with types and labels, or a JSON Schema with properties, items and $ref/$defs (as Pydantic or Zod emit). Types: string, number, integer, money, date, email, phone, url, boolean, object (a section such as "Bill to"), array (table rows, or a list when items is a scalar type). Sources are keyed by dotted path, e.g. bill_to.email.`}, "model": langProp, "preset": presetProp, "settings": settingsProp}, "path")},
	{Name: "suggest_schema", Description: "Propose an extraction schema from a sample document's key/value pairs, sections (as nested objects) and tables, to edit and pass to extract_fields.",
		InputSchema: obj(map[string]any{"path": pathProp, "model": langProp}, "path")},
	{Name: "list_models", Description: "List OCR models to pass as model: reviewed models (reviewed: true; family, variant, languages, score, ready = downloaded), then models installed from Hugging Face (reviewed: false).",
		InputSchema: obj(map[string]any{})},
}

// Serve runs the server on stdin/stdout until stdin closes.
func Serve(store *models.Store, version string) error {
	return serve(store, version, os.Stdin, os.Stdout)
}

func serve(store *models.Store, version string, in io.Reader, out io.Writer) error {
	sc := bufio.NewScanner(in)
	sc.Buffer(make([]byte, 1<<20), 64<<20)
	enc := json.NewEncoder(out)
	for sc.Scan() {
		var req request
		if err := json.Unmarshal(sc.Bytes(), &req); err != nil {
			enc.Encode(response{JSONRPC: "2.0", ID: json.RawMessage("null"), Error: &rpcError{-32700, "parse error"}})
			continue
		}
		if len(req.ID) == 0 { // notification
			continue
		}
		res, err := handle(store, version, req)
		resp := response{JSONRPC: "2.0", ID: req.ID, Result: res}
		if err != nil {
			resp.Result, resp.Error = nil, err
		}
		if err := enc.Encode(resp); err != nil {
			return err
		}
	}
	return sc.Err()
}

func handle(store *models.Store, version string, req request) (any, *rpcError) {
	switch req.Method {
	case "initialize":
		return map[string]any{
			"protocolVersion": protocolVersion,
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]any{"name": "ocrkit", "version": version},
			"instructions":    "Local OCR: parse_document for Markdown/text, extract_fields for schema extraction with citations and confidence, suggest_schema to draft a schema from a sample.",
		}, nil
	case "ping":
		return map[string]any{}, nil
	case "tools/list":
		return map[string]any{"tools": tools}, nil
	case "tools/call":
		var p struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &p); err != nil {
			return nil, &rpcError{-32602, "invalid params"}
		}
		text, err := call(store, p.Name, p.Arguments)
		if err != nil {
			// Tool errors are results, so the model can read and react to them.
			return map[string]any{"content": []map[string]any{{"type": "text", "text": err.Error()}}, "isError": true}, nil
		}
		return map[string]any{"content": []map[string]any{{"type": "text", "text": text}}}, nil
	}
	return nil, &rpcError{-32601, "method not found: " + req.Method}
}

type args struct {
	Path     string          `json:"path"`
	Format   string          `json:"format"`
	Lang     string          `json:"lang"`
	Model    string          `json:"model"`
	Preset   string          `json:"preset"`
	Settings *app.Settings   `json:"settings"`
	Schema   json.RawMessage `json:"schema"`
}

func call(store *models.Store, name string, raw json.RawMessage) (string, error) {
	var a args
	if len(raw) > 0 {
		if err := json.Unmarshal(raw, &a); err != nil {
			return "", fmt.Errorf("arguments: %w", err)
		}
	}
	if name == "list_models" {
		b, _ := json.MarshalIndent(map[string]any{"models": store.Sets()}, "", "  ")
		return string(b), nil
	}
	if a.Path == "" {
		return "", fmt.Errorf("path is required")
	}
	data, err := os.ReadFile(a.Path)
	if err != nil {
		return "", err
	}
	st := a.Settings
	if a.Preset != "" {
		p, ok := app.Presets[a.Preset]
		if !ok {
			return "", fmt.Errorf("unknown preset %q", a.Preset)
		}
		if st == nil {
			st = &p
		}
	}
	var schema *doc.Schema
	if name == "extract_fields" && len(a.Schema) > 0 && string(a.Schema) != "null" {
		if schema, err = doc.ParseSchema(a.Schema); err != nil {
			return "", err
		}
	}
	res, err := app.Process(store, app.Request{Data: data, Name: filepath.Base(a.Path), Schema: schema, DayFirst: true, Spec: models.Spec{Model: a.Model, Lang: a.Lang}, Settings: st})
	if err != nil {
		return "", err
	}
	switch name {
	case "parse_document":
		switch a.Format {
		case "", "markdown", "md":
			return res.Markdown, nil
		case "text":
			return res.Text, nil
		case "json":
			b, err := res.Document.JSON(true)
			return string(b), err
		}
		return "", fmt.Errorf("unknown format %q", a.Format)
	case "extract_fields":
		b, err := json.MarshalIndent(res.Extraction, "", "  ")
		return string(b), err
	case "suggest_schema":
		return string(doc.SchemaJSON(doc.SuggestSchema(res.Document, res.Extraction, true))), nil
	}
	return "", fmt.Errorf("unknown tool %q", name)
}
