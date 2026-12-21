package models

import (
	"sort"

	"github.com/CathalByrneGit/ocrkit/hub"
)

// Built-in language packs: PaddleOCR (Apache-2.0) converted to ONNX, pinned.
const (
	packRepo     = "monkt/paddleocr-onnx"
	packRevision = "7b02d0a30a07ba2b92ad1ff5a8941ae2c633de65"
	packDet      = "detection/v3/det.onnx"
)

// Pack is a built-in OCR language pack.
type Pack struct {
	Name   string
	Covers string
}

func (p Pack) det() Ref  { return Ref{Repo: packRepo, Path: packDet} }
func (p Pack) rec() Ref  { return Ref{Repo: packRepo, Path: "languages/" + p.Name + "/rec.onnx"} }
func (p Pack) dict() Ref { return Ref{Repo: packRepo, Path: "languages/" + p.Name + "/dict.txt"} }

// SizeMB is the recognition model download size.
func (p Pack) SizeMB() float64 { return float64(knownFiles[packRepo+"/"+p.rec().Path].Size) / 1e6 }

// Files lists the pack's file references.
func (p Pack) Files() []Ref { return []Ref{p.det(), p.rec(), p.dict()} }

var packs = map[string]Pack{}

// pinned is a file fixed at one revision, with its size and SHA-256.
type pinned struct {
	Rev string
	hub.File
}

// pinned files (packs, catalogue entries, table model), keyed by repo/path
var knownFiles = map[string]pinned{}

func pin(repo, rev, path string, size int64, sha string) Ref {
	knownFiles[repo+"/"+path] = pinned{rev, hub.File{Path: path, Size: size, SHA256: sha}}
	return Ref{Repo: repo, Path: path}
}

func initPacks() {
	add := func(name, covers string, recSize int64, recSHA string, dictSize int64) {
		packs[name] = Pack{name, covers}
		p := packs[name]
		pin(packRepo, packRevision, p.rec().Path, recSize, recSHA)
		pin(packRepo, packRevision, p.dict().Path, dictSize, "")
	}
	pin(packRepo, packRevision, packDet, 2429873, "ee40e80071ba3a320d4efda75f3e22047a7d049e9bf7bcaaf9daea23fc21b935")
	add("english", "English", 7830888, "4e16deb22c4da6468bdca539b2cd3c8687825538b67109177c47d359ab994cd7", 1416)
	add("latin", "English, French, German, Spanish, Italian, Portuguese, Dutch, Polish, Nordic, Turkish, ...", 7862832, "614ffc2d6d3902d360fad7f1b0dd455ee45e877069d14c4e51a99dc4ef144409", 1634)
	add("chinese", "Chinese (simplified/traditional), Japanese, English", 84468836, "26fa4f47060f58e25962b9af6beaee05c8182b90e026c4ecc6db165d9dfdc38a", 74012)
	add("korean", "Korean, English", 13401252, "322f140154c820fcb83c3d24cfe42c9ec70dd1a1834163306a7338136e4f1eaa", 47451)
	add("eslav", "Russian, Ukrainian, Belarusian", 7870092, "dc6bf0e855247decce214ba6dae5bc135fa0ad725a5918a7fcfb59fad6c9cdee", 1663)
	add("greek", "Greek", 7791200, "13373f736dbb229e96945fc41c2573403d91503b0775c7b7294839e0c5f3a7a3", 1103)
	add("arabic", "Arabic, Persian, Urdu", 8978664, "7982d371612785238fd99080cff36354deaec84fdc6ff7da9c82af4243fa0c9a", 405)
	add("hindi", "Hindi, Marathi, Nepali", 8980224, "43df175fa3c877fbf7bcc4e5bd1e203e24ec450cd3ea96c9e802c86e39a4d4cf", 508)
	add("thai", "Thai", 7873480, "2b6e56b1872200349e227574c25aeb0e0f9af9b8356e9ff5f75ac543a535669a", 1767)
	add("tamil", "Tamil", 8970084, "fba9a00af746c8f3ef4f091cf966880222cd7245a60f6a953670593630c0ca4f", 352)
	add("telugu", "Telugu", 8976064, "669946d9ad4de93e8d1b13f7e72c59cc2cc2de91bb24e22aad7503a6cc5757ee", 429)
}

// Packs lists built-in language packs.
func Packs() []Pack {
	var out []Pack
	for _, p := range packs {
		out = append(out, p)
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// LookupPack returns a pack by name.
func LookupPack(name string) (Pack, bool) { p, ok := packs[name]; return p, ok }
