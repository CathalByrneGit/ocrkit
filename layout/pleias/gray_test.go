package pleias

import (
	"image"
	"image/color"
	"math/rand"
	"testing"
)

// grayRef is the reference conversion: OpenCV's BGR2GRAY on each pixel's
// non-premultiplied 8-bit colour.
func grayRef(img image.Image) *image.Gray {
	b := img.Bounds()
	g := image.NewGray(image.Rect(0, 0, b.Dx(), b.Dy()))
	for y := 0; y < b.Dy(); y++ {
		for x := 0; x < b.Dx(); x++ {
			c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
			g.Pix[y*g.Stride+x] = uint8((int(c.R)*4899 + int(c.G)*9617 + int(c.B)*1868 + 8192) >> 14)
		}
	}
	return g
}

func testImages() map[string]image.Image {
	r := rand.New(rand.NewSource(1))
	rect := image.Rect(3, 5, 70, 41) // non-zero origin
	rgba, nrgba, rgbaA := image.NewRGBA(rect), image.NewNRGBA(rect), image.NewRGBA(rect)
	ycc := image.NewYCbCr(rect, image.YCbCrSubsampleRatio420)
	gray16 := image.NewGray16(rect)
	gray := image.NewGray(rect)
	r.Read(gray.Pix)
	for y := rect.Min.Y; y < rect.Max.Y; y++ {
		for x := rect.Min.X; x < rect.Max.X; x++ {
			c := color.NRGBA{uint8(r.Intn(256)), uint8(r.Intn(256)), uint8(r.Intn(256)), 255}
			rgba.Set(x, y, c)
			nrgba.Set(x, y, color.NRGBA{c.R, c.G, c.B, uint8(r.Intn(256))})
			rgbaA.Set(x, y, color.NRGBA{c.R, c.G, c.B, uint8(r.Intn(256))})
			gray16.Set(x, y, color.Gray16{uint16(r.Intn(65536))})
		}
	}
	for i := range ycc.Y {
		ycc.Y[i] = uint8(r.Intn(256))
	}
	for i := range ycc.Cb {
		ycc.Cb[i], ycc.Cr[i] = uint8(r.Intn(256)), uint8(r.Intn(256))
	}
	return map[string]image.Image{"rgba": rgba, "rgba-alpha": rgbaA, "nrgba": nrgba, "ycbcr": ycc, "gray16": gray16,
		"rgba-sub": rgba.SubImage(image.Rect(10, 9, 50, 30)), "gray-sub": gray.SubImage(image.Rect(10, 9, 50, 30))}
}

func TestGrayMatchesReference(t *testing.T) {
	for name, img := range testImages() {
		got, want := Gray(img), grayRef(img)
		if got.Bounds() != want.Bounds() {
			t.Fatalf("%s: bounds %v, want %v", name, got.Bounds(), want.Bounds())
		}
		for i := range want.Pix {
			if got.Pix[i] != want.Pix[i] {
				t.Fatalf("%s: pixel %d = %d, want %d", name, i, got.Pix[i], want.Pix[i])
			}
		}
	}
}

func BenchmarkGrayA4(b *testing.B) {
	page := image.NewRGBA(image.Rect(0, 0, 2480, 3508))
	for i := range page.Pix {
		page.Pix[i] = 255 // an opaque white page
	}
	imgs := map[string]image.Image{
		"rgba":  page,
		"ycbcr": image.NewYCbCr(image.Rect(0, 0, 2480, 3508), image.YCbCrSubsampleRatio420),
	}
	for name, img := range imgs {
		b.Run(name, func(b *testing.B) {
			for range b.N {
				Gray(img)
			}
		})
	}
}
