package web

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/CathalByrneGit/ocrkit/models"
)

func TestModelsAPIShape(t *testing.T) {
	h := Handler(&models.Store{Dir: t.TempDir(), Offline: true}, "test")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("GET", "/api/models", nil))
	var got map[string]json.RawMessage
	if err := json.Unmarshal(rec.Body.Bytes(), &got); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"known", "known_checked", "packs", "installed"} {
		if _, ok := got[k]; ok {
			t.Errorf("response still has %q", k)
		}
	}
	if _, ok := got["others"]; !ok {
		t.Error("no others")
	}
	var sets []models.Set
	json.Unmarshal(got["sets"], &sets)
	if len(sets) == 0 || sets[0].Kind != "catalogue" || sets[0].ID != models.DefaultModel {
		t.Fatalf("sets[0] = %+v", sets)
	}
}

func TestPullUnknownModel(t *testing.T) {
	h := Handler(&models.Store{Dir: t.TempDir(), Offline: true}, "test")
	for _, body := range []string{`{"id":"nope"}`, `{"lang":"nope"}`} {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("POST", "/api/models/pull", strings.NewReader(body)))
		if rec.Code != http.StatusNotFound {
			t.Errorf("%s: code %d", body, rec.Code)
		}
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("DELETE", "/api/models/catalogue?id=ppocr-v6-tiny", nil))
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "not downloaded") {
		t.Errorf("remove: %d %s", rec.Code, rec.Body)
	}
}

func TestRemoveTablesAPI(t *testing.T) {
	h := Handler(&models.Store{Dir: t.TempDir(), Offline: true}, "test")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest("DELETE", "/api/models/catalogue?id=pleias-tables", nil))
	if rec.Code != http.StatusConflict || !strings.Contains(rec.Body.String(), "Pleias tables is not downloaded") {
		t.Errorf("remove tables: %d %s", rec.Code, rec.Body)
	}
}
