package models

import (
	"errors"
	"os"

	"github.com/CathalByrneGit/ocrkit/layout/pleias"
)

// PleiasRepo holds Pleias-OCR's table structure model (rel2).
const PleiasRepo = "PleIAs/Pleias-OCR"

// ErrNoTableModel says how to install the table structure model.
var ErrNoTableModel = errors.New("Pleias tables need rel2: run ocrkit models install " + PleiasRepo + " -p 'rel2*'")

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
