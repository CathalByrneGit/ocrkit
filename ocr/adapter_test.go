package ocr

import (
	"strings"
	"testing"
)

func TestParseConfig(t *testing.T) {
	// docTR-style config.json
	c := ParseConfig([]byte(`{"mean":[0.694,0.695,0.693],"std":[0.299,0.296,0.301],"input_shape":[3,32,128],"vocab":"0123abc"}`))
	if strings.Join(c.Vocab, "") != "0123abc" || len(c.Mean) != 3 || c.InputShape[2] != 128 {
		t.Errorf("json: %+v", c)
	}
	// EasyOCR-style YAML card, nested and quoted with escapes
	c = ParseConfig([]byte("model_info:\n  character_set: \"01ab\\\"#\"\n  num_classes: 7\nspecifications:\n  input_shape: [1, 1, 32, 100]  # gray\n"))
	if strings.Join(c.Vocab, "") != `01ab"#` || len(c.InputShape) != 4 {
		t.Errorf("yaml: %+v", c)
	}
	// nested JSON (e.g. {"preprocess": {...}, "postprocess": {"character": [...]}})
	c = ParseConfig([]byte(`{"postprocess":{"character":["a","b","ab"]}}`))
	if len(c.Vocab) != 3 || c.Vocab[2] != "ab" {
		t.Errorf("nested: %+v", c)
	}
}

func TestLoadDictLines(t *testing.T) {
	if d := LoadDictLines([]byte("a\nb\n \nc\n")); len(d) != 4 || d[2] != " " {
		t.Errorf("per line: %q", d)
	}
	if d := LoadDictLines([]byte("0123456789abc\n")); len(d) != 13 || d[10] != "a" {
		t.Errorf("one line: %q", d)
	}
	if d := LoadDict([]byte("a\nb")); len(d) != 4 || d[0] != "" || d[3] != " " {
		t.Errorf("paddle: %q", d)
	}
}

func TestWordGap(t *testing.T) {
	// proportional font: letter gaps 1-3 px, spaces 8 px
	if g := wordGap([]int{2, 1, 3, 8, 2, 2, 9, 1}, 30); g != 8 {
		t.Errorf("proportional: %d", g)
	}
	// monospace (measured on "Bill To: Acme Corporation Ltd."): narrow
	// letters leave gaps up to 11 px, spaces 16+ px
	if g := wordGap([]int{6, 11, 8, 17, 2, 6, 19, 1, 3, 2, 16, 2, 5, 4, 2, 5, 3, 3, 8, 6, 3, 18, 3, 4, 4}, 27); g != 16 {
		t.Errorf("monospace: %d", g)
	}
	// a single word: no clear jump, nothing splits below half the height
	if g := wordGap([]int{2, 3, 2, 3}, 30); g != 15 {
		t.Errorf("one word: %d", g)
	}
}

func TestSegmentWords(t *testing.T) {
	// three black blocks on white: 10 px, gap 3, 10 px, gap 12, 10 px
	h, w := 20, 60
	img := &RGB{W: w, H: h, Pix: make([]uint8, w*h*3)}
	for i := range img.Pix {
		img.Pix[i] = 255
	}
	for _, span := range [][2]int{{2, 12}, {15, 25}, {37, 47}} {
		for y := 5; y < 15; y++ {
			for x := span[0]; x < span[1]; x++ {
				copy(img.Pix[(y*w+x)*3:], []uint8{0, 0, 0})
			}
		}
	}
	got := segmentWords(img)
	if len(got) != 2 || got[0][1] > 37 || got[1][0] < 25 {
		t.Errorf("spans: %v", got)
	}
}

func TestEditDistance(t *testing.T) {
	for _, c := range []struct {
		a, b string
		d    int
	}{{"invoice", "Invoice", 0}, {"invdice", "invoice", 1}, {"", "abc", 3}, {"total", "tota", 1}} {
		if d := editDistance(c.a, c.b); d != c.d {
			t.Errorf("%q %q: %d", c.a, c.b, d)
		}
	}
}

func TestRenderWord(t *testing.T) {
	img := renderWord("Invoice", 32)
	if img == nil || img.H != 32 || img.W < 60 {
		t.Fatalf("render: %+v", img)
	}
	dark := 0
	for i := 0; i < len(img.Pix); i += 3 {
		if img.Pix[i] < 128 {
			dark++
		}
	}
	if dark < 50 {
		t.Errorf("rendered %d dark pixels", dark)
	}
}

func TestParseConfigPerModel(t *testing.T) {
	data := []byte(`{"base": ["a", "b", " "], "world": ["x"], "hw_latin": ["l"]}`)
	for model, want := range map[string]string{"rec_base.onnx": "a", "onnx/rec_world.onnx": "x", "rec_hw_latin.onnx": "l", "hw_latin": "l"} {
		if got := ParseConfigFor(data, model).Vocab; len(got) == 0 || got[0] != want {
			t.Errorf("%s: %q", model, got)
		}
	}
	if got := ParseConfigFor(data, "other.onnx").Vocab; got != nil {
		t.Errorf("no match should give nothing, got %q", got)
	}
	if got := ParseConfig([]byte(`["0","1"]`)).Vocab; len(got) != 2 {
		t.Errorf("plain list: %q", got)
	}
}

func TestInvertNorm(t *testing.T) {
	mean, std, ok := normPreset("invert")
	if !ok {
		t.Fatal("invert missing")
	}
	f := &feeder{ch: 1, mean: mean, std: std}
	if v := (1 - mean[0]) / std[0]; v != 0 { // white paper
		t.Errorf("white → %v", v)
	}
	if v := (0 - mean[0]) / std[0]; v != 1 { // black ink
		t.Errorf("black → %v", v)
	}
	if f.pad(0) != 0 {
		t.Errorf("pad %v, want paper (0)", f.pad(0))
	}
}

// PaddleX exports (PaddlePaddle/PP-OCRv5_*_rec_onnx and later) keep the
// character list as a YAML block list under PostProcess.character_dict.
func TestParseConfigPaddleXYAML(t *testing.T) {
	yml := "Global:\n  model_name: PP-OCRv5_mobile_rec\nPreProcess:\n  transform_ops:\n  - RecResizeImg:\n      image_shape:\n      - 3\n      - 48\n      - 320\n" +
		"PostProcess:\n  name: CTCLabelDecode\n  character_dict:\n  - 　\n  - a\n  - '#'\n  - ':'\n  - ''''\n  - \"\\\"\"\n  - '-'\n  - ' '\n" +
		"  use_space_char: true\nOther:\n  - not a character\n"
	cfg := ParseConfig([]byte(yml))
	want := []string{"　", "a", "#", ":", "'", `"`, "-", " "}
	if len(cfg.Vocab) != len(want) {
		t.Fatalf("vocab = %q, want %q", cfg.Vocab, want)
	}
	for i := range want {
		if cfg.Vocab[i] != want[i] {
			t.Errorf("vocab[%d] = %q, want %q", i, cfg.Vocab[i], want[i])
		}
	}
}
