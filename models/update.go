package models

import (
	"archive/tar"
	"compress/gzip"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// FormulasRepo is the GitHub repository ocrkit's catalogue comes from.
const FormulasRepo = "CathalByrneGit/ocr-formulas"

// githubAPI is GitHub's REST base URL (a variable for tests).
var githubAPI = "https://api.github.com"

var (
	githubClient = &http.Client{Timeout: 2 * time.Minute}
	hexSHA       = regexp.MustCompile(`^[0-9a-f]{40}$`)
)

const (
	maxCatalogueFile  = 1 << 20  // bytes per formula or verification file
	maxCatalogueFiles = 1000     // formulas in one catalogue
	maxCatalogueTar   = 64 << 20 // bytes read from the repository tarball
)

// catalogueDir is where an updated catalogue is kept in the cache.
func (s *Store) catalogueDir() string { return filepath.Join(s.dir(), "catalogue") }

// UpdateCatalogue fetches ocr-formulas at ref (a branch, tag or commit;
// "" for main), checks every formula and ocrkit's verification list, saves
// them in the cache and starts using them. It returns the commit read.
func (s *Store) UpdateCatalogue(ref string) (string, error) {
	if s.Offline {
		return "", errors.New("offline mode: cannot update the catalogue")
	}
	if ref == "" {
		ref = "main"
	}
	sha, err := githubSHA(ref)
	if err != nil {
		return "", err
	}
	files, err := githubCatalogue(sha)
	if err != nil {
		return "", err
	}
	files["SOURCE"] = []byte(sha + "\n" + time.Now().UTC().Format(time.DateOnly) + "\n")
	// Write beside the old copy, then swap, so a failure leaves it intact.
	dir := s.catalogueDir()
	tmp := dir + ".new"
	os.RemoveAll(tmp)
	defer os.RemoveAll(tmp)
	for name, b := range files {
		p := filepath.Join(tmp, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			return "", err
		}
		if err := os.WriteFile(p, b, 0o644); err != nil {
			return "", err
		}
	}
	snap, err := ReadSnapshot(os.DirFS(tmp), catalogueLabel(files["SOURCE"]))
	if err != nil {
		return "", fmt.Errorf("ocr-formulas %s: %w", short(sha), err)
	}
	if err := UseSnapshot(snap); err != nil {
		return "", fmt.Errorf("ocr-formulas %s: %w", short(sha), err)
	}
	os.RemoveAll(dir)
	if err := os.Rename(tmp, dir); err != nil {
		return "", err
	}
	s.mu.Lock()
	s.engines = nil // entries may now name other files
	s.mu.Unlock()
	return sha, nil
}

// LoadCatalogue uses the catalogue saved by UpdateCatalogue, if there is
// one. A saved copy that no longer reads (say, from a newer schema) is
// reported and the built-in catalogue is kept.
func (s *Store) LoadCatalogue() error {
	dir := s.catalogueDir()
	src, err := os.ReadFile(filepath.Join(dir, "SOURCE"))
	if errors.Is(err, os.ErrNotExist) {
		return nil
	} else if err != nil {
		return err
	}
	snap, err := ReadSnapshot(os.DirFS(dir), catalogueLabel(src))
	if err == nil {
		err = UseSnapshot(snap)
	}
	if err != nil {
		return fmt.Errorf("saved catalogue in %s (run ocrkit models update, or delete it): %w", dir, err)
	}
	return nil
}

func catalogueLabel(source []byte) string {
	f := strings.Fields(string(source))
	if len(f) < 2 || !hexSHA.MatchString(f[0]) {
		return "updated (unknown commit)"
	}
	return "ocr-formulas " + short(f[0]) + ", updated " + f[1]
}

func short(sha string) string { return sha[:min(12, len(sha))] }

// githubSHA resolves ref to a commit of FormulasRepo.
func githubSHA(ref string) (string, error) {
	req, err := http.NewRequest("GET", githubAPI+"/repos/"+FormulasRepo+"/commits/"+escapeRef(ref), nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Accept", "application/vnd.github.sha")
	b, err := githubDo(req, 1<<10)
	if err != nil {
		return "", fmt.Errorf("ocr-formulas %q: %w", ref, err)
	}
	sha := strings.TrimSpace(string(b))
	if !hexSHA.MatchString(sha) {
		return "", fmt.Errorf("ocr-formulas %q: GitHub did not return a commit", ref)
	}
	return sha, nil
}

// escapeRef escapes a ref for a URL path, keeping the slashes of a branch
// name like "claude/x".
func escapeRef(ref string) string {
	parts := strings.Split(ref, "/")
	for i, p := range parts {
		parts[i] = strings.NewReplacer("%", "%25", "?", "%3F", "#", "%23", " ", "%20").Replace(p)
	}
	return strings.Join(parts, "/")
}

// githubCatalogue reads formulas/*.json and verification/ocrkit.json from
// the repository's tarball at sha.
func githubCatalogue(sha string) (map[string][]byte, error) {
	req, err := http.NewRequest("GET", githubAPI+"/repos/"+FormulasRepo+"/tarball/"+sha, nil)
	if err != nil {
		return nil, err
	}
	resp, err := githubSend(req)
	if err != nil {
		return nil, fmt.Errorf("ocr-formulas %s: %w", short(sha), err)
	}
	defer resp.Body.Close()
	zr, err := gzip.NewReader(io.LimitReader(resp.Body, maxCatalogueTar))
	if err != nil {
		return nil, fmt.Errorf("ocr-formulas %s: %w", short(sha), err)
	}
	tr := tar.NewReader(zr)
	files := map[string][]byte{}
	for {
		h, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, fmt.Errorf("ocr-formulas %s: %w", short(sha), err)
		}
		if h.Typeflag != tar.TypeReg {
			continue
		}
		// Entries sit under one top folder, "<owner>-<repo>-<sha>/".
		_, name, ok := strings.Cut(h.Name, "/")
		if !ok {
			continue
		}
		dir, base := path.Split(name)
		if !(dir == "formulas/" && strings.HasSuffix(base, ".json")) && name != "verification/ocrkit.json" {
			continue
		}
		if h.Size > maxCatalogueFile {
			return nil, fmt.Errorf("ocr-formulas %s: %s is over %d bytes", short(sha), name, maxCatalogueFile)
		}
		if len(files) >= maxCatalogueFiles {
			return nil, fmt.Errorf("ocr-formulas %s: over %d files", short(sha), maxCatalogueFiles)
		}
		b, err := io.ReadAll(io.LimitReader(tr, maxCatalogueFile+1))
		if err != nil {
			return nil, err
		}
		files[name] = b
	}
	if _, ok := files["verification/ocrkit.json"]; !ok {
		return nil, fmt.Errorf("ocr-formulas %s has no verification/ocrkit.json", short(sha))
	}
	return files, nil
}

func githubSend(req *http.Request) (*http.Response, error) {
	req.Header.Set("User-Agent", "ocrkit")
	resp, err := githubClient.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != http.StatusOK {
		resp.Body.Close()
		return nil, fmt.Errorf("GitHub: %s", resp.Status)
	}
	return resp, nil
}

func githubDo(req *http.Request, limit int64) ([]byte, error) {
	resp, err := githubSend(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(io.LimitReader(resp.Body, limit))
}
