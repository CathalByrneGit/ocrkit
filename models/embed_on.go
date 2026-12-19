//go:build embedmodels

package models

import (
	"embed"
	"io/fs"
)

// Models copied into models/assets/ (see `make embed`) are compiled into the
// binary, so it works fully offline with zero setup.
//
//go:embed all:assets
var assets embed.FS

func embedded(path string) ([]byte, bool) {
	b, err := fs.ReadFile(assets, "assets/"+path) // assets/<owner>/<repo>/<path>
	return b, err == nil
}

// EmbeddedBuild reports whether models are compiled in.
const EmbeddedBuild = true
