package ocr

import "testing"

// TestResizeArea checks area averaging: a 4×4 checkerboard of 0/255
// shrunk to 2×2 averages to mid-grey, and a uniform image stays uniform at
// a non-integer ratio.
func TestResizeArea(t *testing.T) {
	m := &RGB{W: 4, H: 4, Pix: make([]uint8, 4*4*3)}
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			if (x+y)%2 == 0 {
				for c := 0; c < 3; c++ {
					m.Pix[(y*4+x)*3+c] = 255
				}
			}
		}
	}
	for _, v := range m.Resize(2, 2).Pix {
		if v < 127 || v > 128 {
			t.Fatalf("checkerboard → %d, want ~128", v)
		}
	}
	u := &RGB{W: 7, H: 5, Pix: make([]uint8, 7*5*3)}
	for i := range u.Pix {
		u.Pix[i] = 200
	}
	for _, v := range u.Resize(3, 2).Pix {
		if v != 200 {
			t.Fatalf("uniform → %d", v)
		}
	}
}
