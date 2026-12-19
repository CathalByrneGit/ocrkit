// Package hub is a small client for the Hugging Face Hub: search ONNX models,
// list repository files and download them with checksum verification.
package hub

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// Endpoint is the Hub base URL (override with HF_ENDPOINT, e.g. a mirror).
func Endpoint() string {
	if e := os.Getenv("HF_ENDPOINT"); e != "" {
		return strings.TrimRight(e, "/")
	}
	return "https://huggingface.co"
}

var client = &http.Client{Timeout: 30 * time.Minute}

func get(u string) (*http.Response, error) {
	req, err := http.NewRequest("GET", u, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "ocrkit")
	if tok := os.Getenv("HF_TOKEN"); tok != "" { // private / gated repos
		req.Header.Set("Authorization", "Bearer "+tok)
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode != 200 {
		resp.Body.Close()
		return nil, fmt.Errorf("GET %s: %s", u, resp.Status)
	}
	return resp, nil
}

func getJSON(u string, v any) error {
	resp, err := get(u)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	return json.NewDecoder(resp.Body).Decode(v)
}

// Model is a search hit.
type Model struct {
	ID          string    `json:"id"`
	Downloads   int       `json:"downloads"`
	Likes       int       `json:"likes"`
	Tags        []string  `json:"tags"`
	PipelineTag string    `json:"pipeline_tag"`
	LastMod     time.Time `json:"lastModified"`
	URL         string    `json:"url"` // model page on the Hub
	// UsedStorage is the repo's storage on the Hub in bytes (all LFS
	// files, including older revisions), or 0 if unknown.
	UsedStorage int64 `json:"used_storage"`
}

// RepoSize returns a repo's storage on the Hub in bytes.
func RepoSize(repo string) (int64, error) {
	var v struct {
		UsedStorage int64 `json:"usedStorage"`
	}
	err := getJSON(Endpoint()+"/api/models/"+repo+"?expand[]=usedStorage", &v)
	return v.UsedStorage, err
}

// RepoURL is the web page of a model repository.
func RepoURL(repo string) string { return Endpoint() + "/" + repo }

// Search finds models whose name matches query. With onnxOnly, results are
// restricted to repositories tagged as ONNX.
func Search(query string, onnxOnly bool, limit int) ([]Model, error) {
	q := url.Values{}
	if query != "" {
		q.Set("search", query)
	}
	if onnxOnly {
		q.Set("filter", "onnx") // repos tagged onnx
	}
	q.Set("sort", "downloads")
	q.Set("direction", "-1")
	q.Set("limit", fmt.Sprint(limit))
	q.Set("full", "false")
	var out []Model
	err := getJSON(Endpoint()+"/api/models?"+q.Encode(), &out)
	for i := range out {
		out[i].URL = RepoURL(out[i].ID)
	}
	// The search API has no size field; ask each repo, a few at a time.
	var wg sync.WaitGroup
	sem := make(chan struct{}, 8)
	for i := range out {
		wg.Add(1)
		go func(m *Model) {
			defer wg.Done()
			sem <- struct{}{}
			defer func() { <-sem }()
			m.UsedStorage, _ = RepoSize(m.ID)
		}(&out[i])
	}
	wg.Wait()
	return out, err
}

// File is a file in a model repository.
type File struct {
	Path   string `json:"path"`
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256,omitempty"` // LFS files only
}

// RepoInfo resolves a revision (branch/tag/sha) to a commit and lists files.
func RepoInfo(repo, revision string) (sha string, files []File, err error) {
	if revision == "" {
		revision = "main"
	}
	var info struct {
		SHA string `json:"sha"`
	}
	if err = getJSON(fmt.Sprintf("%s/api/models/%s/revision/%s", Endpoint(), repo, url.PathEscape(revision)), &info); err != nil {
		return "", nil, err
	}
	var tree []struct {
		Type string `json:"type"`
		Path string `json:"path"`
		Size int64  `json:"size"`
		LFS  *struct {
			OID string `json:"oid"`
		} `json:"lfs"`
	}
	if err = getJSON(fmt.Sprintf("%s/api/models/%s/tree/%s?recursive=1", Endpoint(), repo, info.SHA), &tree); err != nil {
		return "", nil, err
	}
	for _, t := range tree {
		if t.Type != "file" {
			continue
		}
		f := File{Path: t.Path, Size: t.Size}
		if t.LFS != nil {
			f.SHA256 = t.LFS.OID
		}
		files = append(files, f)
	}
	return info.SHA, files, nil
}

// Progress is called during downloads with bytes done and total.
type Progress func(done, total int64)

// Download fetches repo@revision/path into dst, verifying size and checksum.
func Download(repo, revision string, f File, dst string, progress Progress) error {
	u := fmt.Sprintf("%s/%s/resolve/%s/%s", Endpoint(), repo, revision, f.Path)
	resp, err := get(u)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	tmp := dst + ".part"
	out, err := os.Create(tmp)
	if err != nil {
		return err
	}
	h := sha256.New()
	var r io.Reader = resp.Body
	if progress != nil {
		r = &progressReader{r: resp.Body, total: f.Size, fn: progress}
	}
	n, err := io.Copy(io.MultiWriter(out, h), r)
	out.Close()
	if err == nil && f.Size > 0 && n != f.Size {
		err = fmt.Errorf("%s: got %d bytes, want %d", f.Path, n, f.Size)
	}
	if err == nil && f.SHA256 != "" && hex.EncodeToString(h.Sum(nil)) != f.SHA256 {
		err = fmt.Errorf("%s: checksum mismatch", f.Path)
	}
	if err != nil {
		os.Remove(tmp)
		return err
	}
	return os.Rename(tmp, dst)
}

type progressReader struct {
	r           io.Reader
	done, total int64
	fn          Progress
	last        time.Time
}

func (p *progressReader) Read(b []byte) (int, error) {
	n, err := p.r.Read(b)
	p.done += int64(n)
	if time.Since(p.last) > 200*time.Millisecond || err == io.EOF {
		p.fn(p.done, p.total)
		p.last = time.Now()
	}
	return n, err
}
