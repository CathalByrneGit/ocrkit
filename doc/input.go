package doc

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	"image/jpeg"
	_ "image/png"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"

	_ "golang.org/x/image/bmp"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"

	"github.com/CathalByrneGit/ocrkit/ocr"
)

// PDFDPI is the resolution used when rasterising PDF pages.
var PDFDPI = 200

// LoadFile reads an image or PDF from disk and returns its pages.
func LoadFile(path string) ([]image.Image, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return Decode(data)
}

// Decode turns image/PDF bytes into page images.
func Decode(data []byte) ([]image.Image, error) { return DecodeDPI(data, 0) }

// DecodeDPI is Decode with a PDF resolution (0 means PDFDPI).
func DecodeDPI(data []byte, dpi int) ([]image.Image, error) {
	if bytes.HasPrefix(data, []byte("%PDF")) {
		if dpi <= 0 {
			dpi = PDFDPI
		}
		return renderPDF(data, dpi)
	}
	img, format, err := image.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, fmt.Errorf("unsupported or corrupt image: %w", err)
	}
	if format == "jpeg" {
		if o := jpegOrientation(data); o > 1 {
			img = applyOrientation(img, o)
		}
	}
	return []image.Image{img}, nil
}

// PDFSupport reports which external PDF rasteriser is available, if any.
func PDFSupport() string {
	for _, tool := range []string{"pdftoppm", "mutool"} {
		if _, err := exec.LookPath(tool); err == nil {
			return tool
		}
	}
	return ""
}

func renderPDF(data []byte, resolution int) ([]image.Image, error) {
	tool := PDFSupport()
	if tool == "" {
		return nil, errors.New("PDF input needs `pdftoppm` (poppler-utils) or `mutool` (mupdf-tools) on PATH; alternatively convert pages to images first")
	}
	dir, err := os.MkdirTemp("", "ocrkit-pdf-")
	if err != nil {
		return nil, err
	}
	defer os.RemoveAll(dir)
	in := filepath.Join(dir, "in.pdf")
	if err := os.WriteFile(in, data, 0o600); err != nil {
		return nil, err
	}
	var cmd *exec.Cmd
	dpi := fmt.Sprint(resolution)
	if tool == "pdftoppm" {
		cmd = exec.Command("pdftoppm", "-r", dpi, "-png", in, filepath.Join(dir, "page"))
	} else {
		cmd = exec.Command("mutool", "draw", "-q", "-r", dpi, "-o", filepath.Join(dir, "page-%d.png"), in)
	}
	if out, err := cmd.CombinedOutput(); err != nil {
		return nil, fmt.Errorf("%s failed: %v: %s", tool, err, strings.TrimSpace(string(out)))
	}
	files, _ := filepath.Glob(filepath.Join(dir, "page-*.png"))
	sort.Slice(files, func(i, j int) bool { return pageNum(files[i]) < pageNum(files[j]) })
	var pages []image.Image
	for _, f := range files {
		b, err := os.ReadFile(f)
		if err != nil {
			return nil, err
		}
		img, _, err := image.Decode(bytes.NewReader(b))
		if err != nil {
			return nil, err
		}
		pages = append(pages, img)
	}
	if len(pages) == 0 {
		return nil, errors.New("PDF produced no pages")
	}
	return pages, nil
}

func pageNum(path string) int {
	base := strings.TrimSuffix(filepath.Base(path), ".png")
	var n int
	fmt.Sscanf(base[strings.LastIndex(base, "-")+1:], "%d", &n)
	return n
}

// jpegOrientation extracts the EXIF orientation tag (1..8), or 0.
func jpegOrientation(b []byte) int {
	if len(b) < 4 || b[0] != 0xFF || b[1] != 0xD8 {
		return 0
	}
	i := 2
	for i+4 <= len(b) {
		if b[i] != 0xFF {
			return 0
		}
		marker := b[i+1]
		size := int(binary.BigEndian.Uint16(b[i+2:]))
		if marker == 0xE1 && i+4+size-2 <= len(b) {
			seg := b[i+4 : i+2+size]
			if len(seg) > 14 && string(seg[:6]) == "Exif\x00\x00" {
				return tiffOrientation(seg[6:])
			}
		}
		if marker == 0xDA { // start of scan
			return 0
		}
		i += 2 + size
	}
	return 0
}

func tiffOrientation(t []byte) int {
	if len(t) < 8 {
		return 0
	}
	var bo binary.ByteOrder
	switch string(t[:2]) {
	case "II":
		bo = binary.LittleEndian
	case "MM":
		bo = binary.BigEndian
	default:
		return 0
	}
	off := int(bo.Uint32(t[4:]))
	if off+2 > len(t) {
		return 0
	}
	n := int(bo.Uint16(t[off:]))
	for k := 0; k < n; k++ {
		e := off + 2 + k*12
		if e+12 > len(t) {
			return 0
		}
		if bo.Uint16(t[e:]) == 0x0112 {
			return int(bo.Uint16(t[e+8:]))
		}
	}
	return 0
}

func applyOrientation(img image.Image, o int) image.Image {
	rgb := ocr.FromImage(img)
	switch o {
	case 3:
		rgb = rgb.Rotate90(2)
	case 6:
		rgb = rgb.Rotate90(3) // rotate 90 CW
	case 8:
		rgb = rgb.Rotate90(1)
	default:
		return img // mirrored variants are rare for documents
	}
	return rgb.ToImage()
}

// EncodeJPEG is a helper for previews.
func EncodeJPEG(img image.Image, quality int) ([]byte, error) {
	var buf bytes.Buffer
	err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: quality})
	return buf.Bytes(), err
}
