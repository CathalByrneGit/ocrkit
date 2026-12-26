package myna

import (
	"archive/zip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"os"
	"regexp"
	"strings"
)

// NumPy's array files, as the model folder ships its word lists and tables.
type array struct {
	descr string // such as "<i4" or "|u1"
	data  []byte
}

var npyDescr = regexp.MustCompile(`'descr':\s*'([^']+)'`)

func readNPY(r io.Reader) (array, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return array{}, err
	}
	bad := errors.New("not a NumPy array")
	if len(b) < 12 || string(b[:6]) != "\x93NUMPY" {
		return array{}, bad
	}
	at, n := 10, int(binary.LittleEndian.Uint16(b[8:]))
	if b[6] > 1 {
		at, n = 12, int(binary.LittleEndian.Uint32(b[8:]))
	}
	if n > len(b)-at {
		return array{}, bad
	}
	head := string(b[at : at+n])
	m := npyDescr.FindStringSubmatch(head)
	if m == nil || strings.Contains(head, "'fortran_order': True") {
		return array{}, bad
	}
	return array{m[1], b[at+n:]}, nil
}

func loadNPY(path string) (array, error) {
	f, err := os.Open(path)
	if err != nil {
		return array{}, err
	}
	defer f.Close()
	a, err := readNPY(f)
	if err != nil {
		err = fmt.Errorf("myna: %s: %w", path, err)
	}
	return a, err
}

func loadNPZ(path string) (map[string]array, error) {
	z, err := zip.OpenReader(path)
	if err != nil {
		return nil, fmt.Errorf("myna: %s: %w", path, err)
	}
	defer z.Close()
	out := map[string]array{}
	for _, f := range z.File {
		r, err := f.Open()
		if err != nil {
			return nil, fmt.Errorf("myna: %s: %w", path, err)
		}
		a, err := readNPY(r)
		r.Close()
		if err != nil {
			return nil, fmt.Errorf("myna: %s: %s: %w", path, f.Name, err)
		}
		out[strings.TrimSuffix(f.Name, ".npy")] = a
	}
	return out, nil
}
