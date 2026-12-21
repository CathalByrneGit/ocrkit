package models

import (
	"errors"
	"path"
	"slices"

	"github.com/CathalByrneGit/ocrkit/layout/pleias"
)

// PleiasRepo holds Pleias-OCR's table structure model (rel2).
const PleiasRepo = "PleIAs/Pleias-OCR"

// TableFiles are the files of PleiasRepo that the table model needs.
var TableFiles = []string{"rel2.onnx", "rel2_gemb.npy"}

// ErrNoTableModel: the table structure model is not downloaded and the
// store is offline.
var ErrNoTableModel = errors.New("Pleias tables are not downloaded (offline mode): run ocrkit models pull " + TablesID)

// isTableFile says whether a file of an installed repo is the table model,
// which reads no text.
func isTableFile(repo, p string) bool {
	return repo == PleiasRepo && slices.Contains(TableFiles, path.Base(p))
}

// TableModel loads Pleias-OCR's rel2, once, downloading it on first use.
func (s *Store) TableModel() (*pleias.Model, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.tables != nil {
		return s.tables, nil
	}
	for _, r := range tableRefs() {
		if ok, _ := s.fileReady(r); ok {
			continue
		}
		if s.Offline {
			return nil, ErrNoTableModel
		}
		if _, err := s.Fetch(r); err != nil {
			return nil, err
		}
	}
	rel, emb := s.cachePath(PleiasRepo, "onnx/rel2.onnx"), s.cachePath(PleiasRepo, "onnx/rel2_gemb.npy")
	m, err := pleias.Load(rel, emb)
	if err != nil {
		return nil, err
	}
	s.tables = m
	return m, nil
}
