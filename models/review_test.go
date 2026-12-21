package models_test

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/CathalByrneGit/ocrkit/app"
	"github.com/CathalByrneGit/ocrkit/models"
)

var space = regexp.MustCompile(`\s+`)

// TestCatalogueReview downloads every catalogue model, reads the review
// pages with default settings (as `ocrkit text` does) and fails if a model
// reads fewer expected strings than its recorded Score. It is how a model
// joins the catalogue: add the entry, run this, record the score.
//
//	OCRKIT_REVIEW=1 OCRKIT_MODELS=<cache> go test ./models -run TestCatalogueReview -v -timeout 60m
//
// OCRKIT_REVIEW_ONLY=id,id limits it to those models.
func TestCatalogueReview(t *testing.T) {
	if os.Getenv("OCRKIT_REVIEW") != "1" {
		t.Skip("set OCRKIT_REVIEW=1 to download and review every catalogue model")
	}
	dir := os.Getenv("OCRKIT_MODELS")
	if dir == "" {
		dir = t.TempDir()
	}
	var expected map[string][]string
	b, err := os.ReadFile(filepath.Join("testdata", "review", "expected.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &expected); err != nil {
		t.Fatal(err)
	}
	store := &models.Store{Dir: dir}
	only := map[string]bool{}
	for _, id := range strings.Split(os.Getenv("OCRKIT_REVIEW_ONLY"), ",") {
		if id != "" {
			only[id] = true
		}
	}
	for _, e := range models.Catalogue() {
		if len(only) > 0 && !only[e.ID] {
			continue
		}
		var want, of int
		if _, err := fmt.Sscanf(e.Score, "%d/%d", &want, &of); err != nil {
			t.Logf("%-18s %s (not checked)", e.ID, e.Score)
			continue
		}
		start := time.Now()
		hits, total := 0, 0
		var misses []string
		for page, strs := range expected {
			data, err := os.ReadFile(filepath.Join("testdata", "review", page))
			if err != nil {
				t.Fatal(err)
			}
			res, err := app.Process(store, app.Request{Data: data, Name: page, Spec: models.Spec{Model: e.ID}})
			if err != nil {
				t.Errorf("%s: %s: %v", e.ID, page, err)
				continue
			}
			text := space.ReplaceAllString(res.Text, " ")
			for _, s := range strs {
				total++
				if strings.Contains(text, s) {
					hits++
				} else {
					misses = append(misses, s)
				}
			}
		}
		t.Logf("%-18s %d/%d  %5.1fs  misses: %s", e.ID, hits, total, time.Since(start).Seconds(), strings.Join(misses, " | "))
		if hits < want {
			t.Errorf("%s reads %d/%d, recorded score %s", e.ID, hits, total, e.Score)
		}
	}
}
