//go:build !embedmodels

package models

func embedded(path string) ([]byte, bool) { return nil, false }

// EmbeddedBuild reports whether models are compiled in.
const EmbeddedBuild = false
