package app

import (
	"errors"
	"fmt"
	"image"
	"time"

	"github.com/CathalByrneGit/ocrkit/doc"
	"github.com/CathalByrneGit/ocrkit/layout/pleias"
	"github.com/CathalByrneGit/ocrkit/models"
	"github.com/CathalByrneGit/ocrkit/ocr"
	"github.com/CathalByrneGit/ocrkit/ocr/myna"
	"github.com/CathalByrneGit/ocrkit/ocr/ocria"
)

// readPageFunc reads one page with a whole-page reader.
type readPageFunc func(img image.Image, number int) (doc.Page, error)

func pleiasPageReader(reader models.Reader, dir string) (readPageFunc, error) {
	if reader.Lock != "" || reader.Pipeline == "pleias-printed-v1" {
		b, err := pleias.OpenBundle(dir)
		if err != nil {
			return nil, err
		}
		e, err := pleias.NewEngine(b)
		if err != nil {
			return nil, err
		}
		e.PrintedOnly = reader.Lock == ""
		return func(img image.Image, n int) (doc.Page, error) {
			r, err := e.Read(img)
			if err != nil {
				return doc.Page{}, err
			}
			r.Page.Number = n
			return r.Page, nil
		}, nil
	}
	rd := pleias.NewReaders(dir)
	return func(img image.Image, n int) (doc.Page, error) {
		var reads []pleias.Reading
		var one pleias.Reading
		var err error
		switch reader.Pipeline {
		case "pleias-linenet-v1":
			reads, err = rd.HandwritingPage(img)
		case "pleias-hw-v1":
			one, err = rd.HandwritingLine(img)
			reads = []pleias.Reading{one}
		case "pleias-math-v1":
			one, err = rd.MathLine(img)
			reads = []pleias.Reading{one}
		default:
			err = fmt.Errorf("no reader for %s", reader.Pipeline)
		}
		if err != nil {
			return doc.Page{}, err
		}
		b := img.Bounds()
		res := &ocr.Result{Width: b.Dx(), Height: b.Dy()}
		for _, l := range reads {
			if l.Text == "" {
				continue
			}
			q := ocr.Quad{{X: l.Box.X0, Y: l.Box.Y0}, {X: l.Box.X1, Y: l.Box.Y0}, {X: l.Box.X1, Y: l.Box.Y1}, {X: l.Box.X0, Y: l.Box.Y1}}
			res.Lines = append(res.Lines, ocr.Line{Text: l.Text, Confidence: float32(l.Confidence), Box: q, BBox: l.Box, DetScore: 1})
		}
		p := doc.Analyze([]*ocr.Result{res}).Pages[0]
		p.Number = n
		return p, nil
	}, nil
}

func mynaPageReader(dir string) (readPageFunc, error) {
	e, err := myna.Open(dir)
	if err != nil {
		return nil, err
	}
	return func(img image.Image, n int) (doc.Page, error) {
		p, err := e.Read(img)
		p.Number = n
		return p, err
	}, nil
}

// processReader is Process for a reader with its own models. Detector and
// recogniser settings do not apply.
func processReader(store *models.Store, req Request, reader models.Reader, start time.Time) (*Result, error) {
	if req.Spec.Det != "" || req.Spec.Rec != "" || req.Spec.Dict != "" {
		return nil, errors.New(reader.ID + " has its own models: -det, -rec and -dict do not apply")
	}
	dir, err := store.ReaderDir(reader.ID) // before reading, so a missing file fails fast
	if err != nil {
		return nil, err
	}
	var read readPageFunc
	var whole *ocria.Engine
	switch reader.ID {
	case models.OcriaID:
		whole, err = ocria.Open(dir)
	case models.MynaID:
		read, err = mynaPageReader(dir)
	default:
		read, err = pleiasPageReader(reader, dir)
	}
	if err != nil {
		return nil, err
	}
	d := PipelineDefaults("", 0)
	d.DPI, d.ReviewBelow = 150, models.ReaderThreshold(reader.ID)
	switch reader.ID {
	case models.OcriaID:
		d.DPI = 250 // its profile's
	case models.MynaID:
		d.DPI = myna.DPI
	}
	st := req.Settings.forModel(d)
	pages, err := doc.DecodeDPI(req.Data, st.DPI)
	if err != nil {
		return nil, err
	}
	out := &doc.Document{}
	var results []*ocr.Result // ocria reads lines; layout is ocrkit's
	for i, img := range pages {
		if whole != nil {
			r, err := whole.Read(img)
			if err != nil {
				return nil, fmt.Errorf("page %d: %w", i+1, err)
			}
			results = append(results, r)
		} else {
			p, err := read(img, i+1)
			if err != nil {
				return nil, fmt.Errorf("page %d: %w", i+1, err)
			}
			out.Pages = append(out.Pages, p)
		}
		if req.Progress != nil {
			req.Progress(i+1, len(pages))
		}
	}
	if whole != nil {
		out = doc.Analyze(results) // headings are judged across pages
	}
	out.Source = req.Name
	return finish(out, req, st, pages, start), nil
}
