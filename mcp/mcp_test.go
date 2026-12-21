package mcp

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/models"
)

func TestProtocol(t *testing.T) {
	in := strings.Join([]string{
		`{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}`,
		`{"jsonrpc":"2.0","method":"notifications/initialized"}`,
		`{"jsonrpc":"2.0","id":2,"method":"tools/list"}`,
		`{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"parse_document","arguments":{}}}`,
		`{"jsonrpc":"2.0","id":4,"method":"nope"}`,
	}, "\n")
	var out bytes.Buffer
	if err := serve(&models.Store{Dir: t.TempDir(), Offline: true}, "test", strings.NewReader(in), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 4 { // the notification gets no reply
		t.Fatalf("want 4 replies, got %d:\n%s", len(lines), out.String())
	}
	var list struct {
		Result struct{ Tools []tool }
	}
	json.Unmarshal([]byte(lines[1]), &list)
	if len(list.Result.Tools) != 4 {
		t.Errorf("tools: %s", lines[1])
	}
	if !strings.Contains(lines[2], `"isError":true`) || !strings.Contains(lines[2], "path is required") {
		t.Errorf("tool error should be a result: %s", lines[2])
	}
	if !strings.Contains(lines[3], `"code":-32601`) {
		t.Errorf("unknown method: %s", lines[3])
	}
}

func TestListModelsReviewed(t *testing.T) {
	store := &models.Store{Dir: t.TempDir(), Offline: true}
	out, err := call(store, "list_models", nil)
	if err != nil {
		t.Fatal(err)
	}
	var got struct {
		Models []struct {
			ID       string `json:"id"`
			Family   string `json:"family"`
			Reviewed bool   `json:"reviewed"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatal(err)
	}
	if len(got.Models) == 0 || got.Models[0].ID != models.DefaultModel || !got.Models[0].Reviewed || got.Models[0].Family != "PaddleOCR v3" {
		t.Fatalf("models[0] = %+v", got.Models)
	}
	for _, tl := range tools {
		if tl.Name == "parse_document" && !strings.Contains(fmt.Sprint(tl.InputSchema), "reviewed models first") {
			t.Error("model property does not describe catalogue ids")
		}
	}
}
