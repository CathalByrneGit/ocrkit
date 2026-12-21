package models

import (
	"sort"
	"strings"
)

// Entry is a reviewed model: it runs fully in ocrkit, in pure Go, and was
// checked to read well on the review pages (see review_test.go). To the
// user it is one choice, "Family · Variant"; its parts stay out of sight.
type Entry struct {
	ID        string // what -model takes
	Family    string // "PaddleOCR v6"
	Variant   string // "Small"
	Languages string
	Note      string
	Score     string // strings read right on the review pages, "N/M"
	Reviewed  string // when, "2026-12"
	Det, Rec  Ref
	Dict      *Ref // character list, or
	Config    *Ref // a config carrying it
}

// Name is how the entry is shown: "PaddleOCR v6 · Small".
func (e Entry) Name() string { return e.Family + " · " + e.Variant }

// Files lists the entry's pinned files.
func (e Entry) Files() []Ref {
	out := []Ref{e.Det, e.Rec}
	for _, r := range []*Ref{e.Dict, e.Config} {
		if r != nil {
			out = append(out, *r)
		}
	}
	return out
}

// Size is the entry's total download size.
func (e Entry) Size() int64 {
	var n int64
	for _, r := range e.Files() {
		n += knownFiles[r.Repo+"/"+r.Path].Size
	}
	return n
}

var catalogue []Entry

// Catalogue lists reviewed models in display order.
func Catalogue() []Entry { return catalogue }

// LookupEntry finds a reviewed model by ID.
func LookupEntry(id string) (Entry, bool) {
	for _, e := range catalogue {
		if e.ID == id {
			return e, true
		}
	}
	return Entry{}, false
}

const reviewed = "2026-12"

var variantNames = map[string]string{"eslav": "East Slavic"}

func init() {
	initPacks()
	// PaddleOCR v3: the language packs, english first.
	ps := Packs()
	sort.SliceStable(ps, func(i, j int) bool { return ps[i].Name == "english" && ps[j].Name != "english" })
	for _, p := range ps {
		v := variantNames[p.Name]
		if v == "" {
			v = strings.ToUpper(p.Name[:1]) + p.Name[1:]
		}
		score := "not scored: the review pages are Latin script"
		if p.Name == "english" || p.Name == "latin" {
			score = "29/29"
		}
		d := p.dict()
		catalogue = append(catalogue, Entry{ID: p.Name, Family: "PaddleOCR v3", Variant: v, Languages: p.Covers,
			Score: score, Reviewed: reviewed, Det: p.det(), Rec: p.rec(), Dict: &d})
	}

	// Paddle publishes each part as its own repository: the reader's
	// inference.yml carries its character list.
	type part struct {
		repo, rev string
		size      int64
		sha       string
	}
	paddle := func(id, family, variant, langs, note string, rec part, ymlSize int64, det part) {
		r := pin("PaddlePaddle/"+rec.repo, rec.rev, "inference.onnx", rec.size, rec.sha)
		c := pin("PaddlePaddle/"+rec.repo, rec.rev, "inference.yml", ymlSize, "")
		d := pin("PaddlePaddle/"+det.repo, det.rev, "inference.onnx", det.size, det.sha)
		catalogue = append(catalogue, Entry{ID: id, Family: family, Variant: variant, Languages: langs, Note: note,
			Score: "29/29", Reviewed: reviewed, Det: d, Rec: r, Config: &c})
	}
	v6 := "Chinese, English"
	paddle("ppocr-v6-tiny", "PaddleOCR v6", "Tiny", v6, "fastest",
		part{"PP-OCRv6_tiny_rec_onnx", "2612ab37152ae0a677521bae4e1e3d4fb4cf7c30", 4462639, "9ef676d6ed3c88256a2d92c640c44f25b0c40947e111b14b8be8f594091563e6"}, 55571,
		part{"PP-OCRv6_tiny_det_onnx", "2ba1506c0380b8f0b03dd142459aac66d4421f6c", 1780590, "193bab7a04fca699a6c82e6abb5b81bdb28177f0abd4062552b04908dafb19f8"})
	paddle("ppocr-v6-small", "PaddleOCR v6", "Small", v6, "",
		part{"PP-OCRv6_small_rec_onnx", "b8f84f0b80c529de40b4fbb3544b84fa7233a513", 21159378, "5435fd747c9e0efe15a96d0b378d5bd157e9492ed8fd80edf08f30d02fa24634"}, 150579,
		part{"PP-OCRv6_small_det_onnx", "28fe5895c24fd108c19eb3e8479f4ab385fbfc62", 9880512, "d73e0058b7a8086bbd57f3d10b8bcd4ff95363f67e06e2762b5e814fe9c9410e"})
	paddle("ppocr-v6-medium", "PaddleOCR v6", "Medium", v6, "slow on CPU",
		part{"PP-OCRv6_medium_rec_onnx", "50c7eacafc52fa7bcf4194e8cd08e46f8558504b", 76554979, "9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba"}, 150580,
		part{"PP-OCRv6_medium_det_onnx", "61323801669c338b7891481ec7bac61ce31b576a", 62032837, "eb13b44b25bb36f89528b68720af8a61d9cf381176107f465db1757b65d086e1"})

	v5det := part{"PP-OCRv5_mobile_det_onnx", "e6f4fa85f00e168c862bc462aebca69eef9b3d3d", 4826518, "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d"}
	v5 := "Chinese, English, Japanese"
	paddle("ppocr-v5-mobile", "PaddleOCR v5", "Mobile", v5, "",
		part{"PP-OCRv5_mobile_rec_onnx", "ed152b8b495f84de93cda5709d768548a9127622", 16534782, "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092"}, 148345, v5det)
	paddle("ppocr-v5-server", "PaddleOCR v5", "Server", v5, "slow on CPU",
		part{"PP-OCRv5_server_rec_onnx", "b70df217f4fd99d14f970bad092cebe7d74cc4d1", 84503027, "d9dc333c9c7b042c6dffb8e33d72b6f65c9c1d463d0a3c2f78174fea55e94752"}, 148345,
		part{"PP-OCRv5_server_det_onnx", "dcf248c4dcc064c6d030db241255f9e8fbc6733a", 88116791, "10803475a591f7dc623e24670fb5752ec94d39a1f8cf069aac1b6f0ce19cfc85"})
	paddle("ppocr-v5-english", "PaddleOCR v5", "English", "English", "",
		part{"en_PP-OCRv5_mobile_rec_onnx", "3fafbc3b5dcf93dd72add9f48368be8a3a2cd33b", 7848423, "b5f833dfc5d0eb71da397b4efa06ebeee9b431b690a47d6af40d77d8eabc557f"}, 3964, v5det)
	paddle("ppocr-v5-latin", "PaddleOCR v5", "Latin", "Latin-script languages", "",
		part{"latin_PP-OCRv5_mobile_rec_onnx", "89d3a50e2c27e2e7cceeab0e944c25c807d5db4f", 8042023, "7888113072263cb471b93f66dd5e2ad70548dc526fa1ace760d0d973dd121498"}, 6817, v5det)

	// Pleias's table structure model: downloads on first use of -layout pleias.
	pin(PleiasRepo, "62cdc1b3e666d80e03c27183315808670ab22a9c", "onnx/rel2.onnx", 12885483, "3a0e69631c3fb44501184973d342f6763ed8fdc559086bddb066831cdc0ae3e6")
	pin(PleiasRepo, "62cdc1b3e666d80e03c27183315808670ab22a9c", "onnx/rel2_gemb.npy", 3145856, "8620132021dd33788850520ab9b54341d448911060c74c13db1a0a376976685c")
}
