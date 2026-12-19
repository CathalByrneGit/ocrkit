package models

// KnownModel is a Hugging Face model checked to read well with ocrkit.
type KnownModel struct {
	Repo   string  `json:"repo"`
	Kind   string  `json:"kind"` // "recognizer" (reads text), "detector" (finds lines) or "layout" (tables)
	SizeMB float64 `json:"size_mb"`
	Score  string  `json:"score"` // strings read right in the test set
	Note   string  `json:"note,omitempty"`
	// Patterns, if set, are the only files to install (base-name globs).
	Patterns []string `json:"patterns,omitempty"`
}

// KnownChecked says when and how KnownModels were checked.
const KnownChecked = "December 2026, on two test invoices (29 known strings), with ocrkit's defaults"

// KnownModels were installed with 'ocrkit models install <repo>' and run
// with nothing else set: recognisers with the default detector, detectors
// under the english pack's recogniser. Models that read noticeably worse
// are left out (the docTR detectors, and English PP-OCRv3 recognisers
// without a € sign).
var KnownModels = []KnownModel{
	{"PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "recognizer", 4, "29/29", "fastest; Chinese and English", nil},
	{"PaddlePaddle/PP-OCRv6_small_rec_onnx", "recognizer", 21, "29/29", "Chinese and English", nil},
	{"PaddlePaddle/PP-OCRv6_medium_rec_onnx", "recognizer", 77, "29/29", "Chinese and English", nil},
	{"PaddlePaddle/PP-OCRv5_mobile_rec_onnx", "recognizer", 17, "29/29", "Chinese, English, Japanese", nil},
	{"PaddlePaddle/PP-OCRv5_server_rec_onnx", "recognizer", 85, "29/29", "Chinese, English, Japanese; slow on CPU", nil},
	{"PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx", "recognizer", 8, "29/29", "English", nil},
	{"PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx", "recognizer", 8, "29/29", "Latin-script languages", nil},
	{"Felix92/onnxtr-crnn-mobilenet-v3-small", "recognizer", 8, "27/29", "docTR CRNN; reads word by word", nil},
	{"Felix92/onnxtr-crnn-mobilenet-v3-large", "recognizer", 18, "27/29", "docTR CRNN; reads word by word", nil},
	{"Felix92/onnxtr-crnn-vgg16-bn", "recognizer", 63, "27/29", "docTR CRNN; reads word by word; slow on CPU", nil},
	{"PaddlePaddle/PP-OCRv6_tiny_det_onnx", "detector", 2, "29/29", "", nil},
	{"PaddlePaddle/PP-OCRv6_small_det_onnx", "detector", 10, "29/29", "", nil},
	{"PaddlePaddle/PP-OCRv5_mobile_det_onnx", "detector", 5, "29/29", "", nil},
	{"PaddlePaddle/PP-OCRv6_medium_det_onnx", "detector", 62, "29/29", "", nil},
	{"PaddlePaddle/PP-OCRv5_server_det_onnx", "detector", 88, "29/29", "slow on CPU", nil},
	{PleiasRepo, "layout", 16, "", "table structure; choose Tables: Pleias model", []string{"rel2*"}},
}
