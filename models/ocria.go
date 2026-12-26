package models

import (
	"fmt"
	"os"
	"path/filepath"
)

// OcriaID names LlamaIndex's OCRia-nano reader. Its code here (ocr/ocria) is
// a port of Apache-2.0 LiteParse; its models are not open source, and ocrkit
// only downloads them for someone who has accepted their licence.
const OcriaID = "ocria-nano-document"

// OcriaTerms is what a user is told before accepting. It summarises the
// licence; the licence itself, downloaded with the models, is what binds.
const OcriaTerms = `ocria-nano-document runs LlamaIndex's OCRia-nano models, which are NOT open source.
Their licence (OCRia-nano Model License) forbids using the models or their output:
  - if your organisation had over $2,000,000 revenue last year, or has raised over
    $2,000,000, unless for personal use or research;
  - as part of any OCR or document parsing product or service that competes with
    LlamaIndex's, whatever your size, except for research. ocrkit is OCR software,
    so treat use through it as research only unless LlamaIndex tells you otherwise;
  - to break the law or infringe others' rights.
Read it: https://huggingface.co/llamaindex/OCRia-nano/blob/main/LICENSE
To accept it and download the models (28 MB):
  ocrkit models pull -accept-license ` + OcriaID

// ocriaLicense is the licence file of the pinned revision.
var ocriaLicense = Artifact{Path: "LICENSE", SHA256: "e371da791402bf9595ecf02adc455905ae453225a978024b9ebe5da9979b16cd", Size: 18676}

func (s *Store) acceptedPath(id string) string { return filepath.Join(s.dir(), "accepted", id) }

// AcceptLicense records that the user accepted a reader's licence.
func (s *Store) AcceptLicense(id string) error {
	if id != OcriaID {
		return fmt.Errorf("%s has no licence to accept", id)
	}
	p := s.acceptedPath(id)
	if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
		return err
	}
	return os.WriteFile(p, []byte(OcriaTerms+"\n"), 0o644)
}

// LicenseAccepted reports whether AcceptLicense has been called for id.
func (s *Store) LicenseAccepted(id string) bool {
	_, err := os.Stat(s.acceptedPath(id))
	return err == nil
}
