package models

import (
	"errors"
	"os"
	"path"
	"slices"

	"github.com/CathalByrneGit/ocrkit/layout/pleias"
)

// PleiasRepo holds Pleias-OCR's table structure model (rel2).
const PleiasRepo = "PleIAs/Pleias-OCR"

// TableFiles are the files of PleiasRepo that the table model needs.
var TableFiles = []string{"rel2.onnx", "rel2_gemb.npy"}

// ErrNoTableModel says how to install the table structure model.
var ErrNoTableModel = errors.New("Pleias tables need rel2: run ocrkit models install " + PleiasRepo + " -p rel2.onnx -p rel2_gemb.npy")

// isTableFile says whether a file of an installed repo is the table model,
// which reads no text.
func isTableFile(repo, p string) bool {
	return repo == PleiasRepo && slices.Contains(TableFiles, path.Base(p))
}

// TableModel loads Pleias-OCR's rel2 from the cache, once.
func (s *Store) TableModel() (*pleias.Model, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.tables != nil {
		return s.tables, nil
	}
	rel, emb := s.cachePath(PleiasRepo, "onnx/rel2.onnx"), s.cachePath(PleiasRepo, "onnx/rel2_gemb.npy")
	for _, p := range []string{rel, emb} {
		if _, err := os.Stat(p); err != nil {
			return nil, ErrNoTableModel
		}
	}
	m, err := pleias.Load(rel, emb)
	if err != nil {
		return nil, err
	}
	s.tables = m
	return m, nil
}
