package models

// KnownModel is a Hugging Face model checked to read well with ocrkit.
type KnownModel struct {
	Repo   string  `json:"repo"`
	Kind   string  `json:"kind"` // "recognizer" (reads text) or "detector" (finds lines)
	SizeMB float64 `json:"size_mb"`
	Score  string  `json:"score"` // strings read right in the test set
	Note   string  `json:"note,omitempty"`
}

// KnownChecked says when and how KnownModels were checked.
const KnownChecked = "December 2026, on two test invoices (29 known strings), with ocrkit's defaults"

// KnownModels were installed with 'ocrkit models install <repo>' and run
// with nothing else set: recognisers with the default detector, detectors
// under the english pack's recogniser. Models that read noticeably worse
// are left out (the docTR detectors, and English PP-OCRv3 recognisers
// without a € sign).
var KnownModels = []KnownModel{
	{"PaddlePaddle/PP-OCRv6_tiny_rec_onnx", "recognizer", 4, "29/29", "fastest; Chinese and English"},
	{"PaddlePaddle/PP-OCRv6_small_rec_onnx", "recognizer", 21, "29/29", "Chinese and English"},
	{"PaddlePaddle/PP-OCRv6_medium_rec_onnx", "recognizer", 77, "29/29", "Chinese and English"},
	{"PaddlePaddle/PP-OCRv5_mobile_rec_onnx", "recognizer", 17, "29/29", "Chinese, English, Japanese"},
	{"PaddlePaddle/PP-OCRv5_server_rec_onnx", "recognizer", 85, "29/29", "Chinese, English, Japanese; slow on CPU"},
	{"PaddlePaddle/en_PP-OCRv5_mobile_rec_onnx", "recognizer", 8, "29/29", "English"},
	{"PaddlePaddle/latin_PP-OCRv5_mobile_rec_onnx", "recognizer", 8, "29/29", "Latin-script languages"},
	{"Felix92/onnxtr-crnn-mobilenet-v3-small", "recognizer", 8, "27/29", "docTR CRNN; reads word by word"},
	{"Felix92/onnxtr-crnn-mobilenet-v3-large", "recognizer", 18, "27/29", "docTR CRNN; reads word by word"},
	{"Felix92/onnxtr-crnn-vgg16-bn", "recognizer", 63, "27/29", "docTR CRNN; reads word by word; slow on CPU"},
	{"PaddlePaddle/PP-OCRv6_tiny_det_onnx", "detector", 2, "29/29", ""},
	{"PaddlePaddle/PP-OCRv6_small_det_onnx", "detector", 10, "29/29", ""},
	{"PaddlePaddle/PP-OCRv5_mobile_det_onnx", "detector", 5, "29/29", ""},
	{"PaddlePaddle/PP-OCRv6_medium_det_onnx", "detector", 62, "29/29", ""},
	{"PaddlePaddle/PP-OCRv5_server_det_onnx", "detector", 88, "29/29", "slow on CPU"},
}
