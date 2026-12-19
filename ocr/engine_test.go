package ocr

import (
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"testing"
)

func TestEngineSample(t *testing.T) {
	dir, img := os.Getenv("OCRKIT_MODELS"), os.Getenv("OCRKIT_SAMPLE")
	if dir == "" || img == "" {
		t.Skip("OCRKIT_MODELS / OCRKIT_SAMPLE not set")
	}
	rd := func(p string) []byte {
		b, err := os.ReadFile(filepath.Join(dir, p))
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	e, err := New(ModelSet{Det: rd("detection/v3/det.onnx"), Rec: rd("languages/english/rec.onnx"), Dict: rd("languages/english/dict.txt")}, Options{})
	if err != nil {
		t.Fatal(err)
	}
	f, _ := os.Open(img)
	im, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	res, err := e.Process(im)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range res.Lines {
		t.Logf("%.3f %-45q %v words=%d", l.Confidence, l.Text, l.BBox, len(l.Words))
	}
	t.Logf("timing det=%v rec=%v total=%v", res.Timing.Detect, res.Timing.Recognize, res.Timing.Total)
}

// TestEngineOtherRec runs a non-Paddle recogniser (OCRKIT_REC, with an
// optional OCRKIT_REC_CONFIG / OCRKIT_REC_DICT) behind the Paddle detector.
func TestEngineOtherRec(t *testing.T) {
	dir, img, rec := os.Getenv("OCRKIT_MODELS"), os.Getenv("OCRKIT_SAMPLE"), os.Getenv("OCRKIT_REC")
	if dir == "" || img == "" || rec == "" {
		t.Skip("OCRKIT_MODELS / OCRKIT_SAMPLE / OCRKIT_REC not set")
	}
	rd := func(p string) []byte {
		if p == "" {
			return nil
		}
		b, err := os.ReadFile(p)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	det := os.Getenv("OCRKIT_DET")
	if det == "" {
		det = filepath.Join(dir, "detection/v3/det.onnx")
	}
	e, err := New(ModelSet{Det: rd(det), Rec: rd(rec), RecName: filepath.Base(rec), Dict: rd(os.Getenv("OCRKIT_REC_DICT")), Config: rd(os.Getenv("OCRKIT_REC_CONFIG"))}, Options{RecAdapter: Adapter{Resize: os.Getenv("OCRKIT_REC_RESIZE"), Norm: os.Getenv("OCRKIT_REC_NORM")}})
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("det %+v", e.Info().Det)
	t.Logf("rec %+v", e.Info().Rec)
	f, _ := os.Open(img)
	im, _, err := image.Decode(f)
	if err != nil {
		t.Fatal(err)
	}
	res, err := e.Process(im)
	if err != nil {
		t.Fatal(err)
	}
	for _, l := range res.Lines {
		t.Logf("%.3f %-45q words=%d %v", l.Confidence, l.Text, len(l.Words), l.BBox)
	}
	t.Logf("timing rec=%v", res.Timing.Recognize)
}
