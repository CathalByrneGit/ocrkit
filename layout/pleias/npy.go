package pleias

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"regexp"
	"strconv"
	"strings"
)

var (
	npyDescr   = regexp.MustCompile(`'descr':\s*'([^']*)'`)
	npyFortran = regexp.MustCompile(`'fortran_order':\s*(True|False)`)
	npyShape   = regexp.MustCompile(`'shape':\s*\(([^)]*)\)`)
)

// ReadNpy reads a little-endian float32 or float64 NumPy array in C order
// and returns it as float32.
func ReadNpy(r io.Reader) (data []float32, shape []int, err error) {
	br := bufio.NewReader(r)
	magic := make([]byte, 8)
	if _, err := io.ReadFull(br, magic); err != nil {
		return nil, nil, err
	}
	if string(magic[:6]) != "\x93NUMPY" {
		return nil, nil, errors.New("npy: not a NumPy file")
	}
	var hlen int
	switch magic[6] {
	case 1:
		var n uint16
		err = binary.Read(br, binary.LittleEndian, &n)
		hlen = int(n)
	case 2, 3:
		var n uint32
		err = binary.Read(br, binary.LittleEndian, &n)
		hlen = int(n)
	default:
		return nil, nil, fmt.Errorf("npy: version %d not supported", magic[6])
	}
	if err != nil {
		return nil, nil, err
	}
	hb := make([]byte, hlen)
	if _, err := io.ReadFull(br, hb); err != nil {
		return nil, nil, err
	}
	h := string(hb)
	d, f, s := npyDescr.FindStringSubmatch(h), npyFortran.FindStringSubmatch(h), npyShape.FindStringSubmatch(h)
	if d == nil || f == nil || s == nil {
		return nil, nil, errors.New("npy: bad header")
	}
	if f[1] == "True" {
		return nil, nil, errors.New("npy: Fortran order not supported")
	}
	n := 1
	for _, p := range strings.Split(s[1], ",") {
		if p = strings.TrimSpace(p); p == "" {
			continue
		}
		v, err := strconv.Atoi(p)
		if err != nil || v < 0 {
			return nil, nil, fmt.Errorf("npy: bad shape %q", s[1])
		}
		shape = append(shape, v)
		n *= v
	}
	data = make([]float32, n)
	switch d[1] {
	case "<f4":
		err = binary.Read(br, binary.LittleEndian, data)
	case "<f8":
		b := make([]float64, n)
		if err = binary.Read(br, binary.LittleEndian, b); err == nil {
			for i, v := range b {
				data[i] = float32(v)
			}
		}
	default:
		return nil, nil, fmt.Errorf("npy: dtype %s not supported", d[1])
	}
	if err != nil {
		return nil, nil, err
	}
	for _, v := range data {
		if math.IsNaN(float64(v)) {
			return nil, nil, errors.New("npy: NaN in data")
		}
	}
	return data, shape, nil
}
