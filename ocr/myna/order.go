package myna

import (
	"math"
	"slices"

	"golang.org/x/text/unicode/bidi"
)

// Reading order: a page is cut at the widest whitespace band nothing crosses,
// recursively.
const (
	minCut = 0.6
	colGap = 0.15 // a gutter can be narrow
)

// block is a layout region: its label and its segments in reading order.
type block struct {
	label string
	segs  []int
	box   [4]float32
	html  string // set for tables
	// locked keeps a block read as page furniture from being made a heading.
	locked bool
}

// xySplit is one split xyCut made: the boxes on each side, the axis and the width
// of the whitespace band.
type xySplit struct {
	first, second []int
	axis          int
	width         float32
}

func unionOf(boxes [][4]float32) [4]float32 {
	u := boxes[0]
	for _, b := range boxes[1:] {
		u = [4]float32{min(u[0], b[0]), min(u[1], b[1]), max(u[2], b[2]), max(u[3], b[3])}
	}
	return u
}

// mostlyRTL reports that most letters are right-to-left.
func mostlyRTL(texts []string) bool {
	n, r := 0, 0
	for _, t := range texts {
		for _, c := range t {
			if isLetterRune(c) {
				n++
				p, _ := bidi.LookupRune(c)
				if k := p.Class(); k == bidi.R || k == bidi.AL {
					r++
				}
			}
		}
	}
	return n > 0 && float64(r) > 0.5*float64(n)
}

func cmpFloat(a, b float32) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

func median32(v []float32) float32 {
	if len(v) == 0 {
		return 0
	}
	s := slices.Clone(v)
	slices.Sort(s)
	n := len(s)
	if n%2 == 1 {
		return s[n/2]
	}
	return (s[n/2-1] + s[n/2]) / 2
}

// leafOrder reads boxes that cannot be cut apart row by row.
func leafOrder(b [][4]float32, rtl bool) []int {
	type row struct {
		ids       []int
		y0, y1, h float64
	}
	order := make([]int, len(b))
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(i, j int) int {
		if c := cmpFloat((b[i][1]+b[i][3])/2, (b[j][1]+b[j][3])/2); c != 0 {
			return c
		}
		return cmpFloat(b[i][0], b[j][0])
	})
	column := func(ids []int, f func([4]float32) float32) float64 {
		v := make([]float32, len(ids))
		for i, k := range ids {
			v[i] = f(b[k])
		}
		return float64(median32(v))
	}
	var rows []row
	for _, i := range order {
		y0, y1 := float64(b[i][1]), float64(b[i][3])
		h := max(y1-y0, 1e-3)
		best, bestOver := -1, 0.0
		for r := len(rows) - 1; r > max(-1, len(rows)-4); r-- {
			over := min(y1, rows[r].y1) - max(y0, rows[r].y0)
			if over >= 0.5*min(h, rows[r].h) && over > bestOver {
				best, bestOver = r, over
			}
		}
		if best < 0 {
			rows = append(rows, row{[]int{i}, y0, y1, h})
			continue
		}
		ids := append(rows[best].ids, i)
		rows[best] = row{ids,
			column(ids, func(x [4]float32) float32 { return x[1] }),
			column(ids, func(x [4]float32) float32 { return x[3] }),
			column(ids, func(x [4]float32) float32 { return x[3] - x[1] })}
	}
	mid := func(r row) float64 { return column(r.ids, func(x [4]float32) float32 { return (x[1] + x[3]) / 2 }) }
	slices.SortStableFunc(rows, func(x, y row) int { return cmpFloat(float32(mid(x)), float32(mid(y))) })
	var out []int
	for _, r := range rows {
		slices.SortStableFunc(r.ids, func(i, j int) int {
			if rtl {
				return cmpFloat(-b[i][2], -b[j][2])
			}
			return cmpFloat(b[i][0], b[j][0])
		})
		out = append(out, r.ids...)
	}
	return out
}

// xyCut orders boxes for reading; unit is the median text size.
func xyCut(boxes [][4]float32, unit float64, rtl bool, splits *[]xySplit) []int {
	gap := float32(max(minCut*unit, 1))
	gutter := float32(max(colGap*unit, 1))
	var split func([]int) []int
	split = func(ids []int) []int {
		if len(ids) <= 1 {
			return ids
		}
		b := make([][4]float32, len(ids))
		for i, k := range ids {
			b[i] = boxes[k]
		}
		leaf := func() (out []int) {
			for _, i := range leafOrder(b, rtl) {
				out = append(out, ids[i])
			}
			return out
		}
		found, score, axis, pos := false, float32(0), 0, float32(0)
		for _, ax := range []int{1, 0} {
			order := make([]int, len(b))
			for i := range order {
				order[i] = i
			}
			slices.SortStableFunc(order, func(i, j int) int { return cmpFloat(b[i][ax], b[j][ax]) })
			g, weight := gap, float32(1)
			if ax == 0 {
				g, weight = gutter, 0.999
			}
			reach := float32(math.Inf(-1))
			for _, k := range order {
				lo := b[k][ax]
				if !math.IsInf(float64(reach), -1) && lo-reach >= g {
					if s := (lo - reach) * weight; !found || s > score {
						found, score, axis, pos = true, s, ax, (reach+lo)/2
					}
				}
				reach = max(reach, b[k][ax+2])
			}
		}
		if !found {
			return leaf()
		}
		var first, second []int
		for i, k := range ids {
			if (b[i][axis]+b[i][axis+2])/2 < pos {
				first = append(first, k)
			} else {
				second = append(second, k)
			}
		}
		if len(first) == 0 || len(second) == 0 {
			return leaf()
		}
		if splits != nil {
			*splits = append(*splits, xySplit{first, second, axis, score})
		}
		if rtl && axis == 0 {
			first, second = second, first
		}
		return append(slices.Clone(split(first)), split(second)...)
	}
	all := make([]int, len(boxes))
	for i := range all {
		all[i] = i
	}
	return split(all)
}

// inLines orders a block's segments by text line, then along the line.
func inLines(segs []segment, ids []int) []int {
	texts := make([]string, len(ids))
	sizes := make([]float32, len(ids))
	for i, k := range ids {
		texts[i], sizes[i] = segs[k].text, float32(segs[k].size)
	}
	if len(ids) < 2 {
		return ids
	}
	rtl := mostlyRTL(texts)
	x := func(i int) float32 {
		if rtl {
			return -segs[i].box[2]
		}
		return segs[i].box[0]
	}
	cy := func(i int) float32 { return (segs[i].box[1] + segs[i].box[3]) / 2 }
	unit := max(float64(median32(sizes))*0.5, 1)
	byY := slices.Clone(ids)
	slices.SortStableFunc(byY, func(i, j int) int {
		if c := cmpFloat(cy(i), cy(j)); c != 0 {
			return c
		}
		return cmpFloat(x(i), x(j))
	})
	var out []int
	from := 0
	for i := 1; i <= len(byY); i++ {
		if i < len(byY) && float64(cy(byY[i])-cy(byY[i-1])) < unit {
			continue
		}
		row := slices.Clone(byY[from:i])
		slices.SortStableFunc(row, func(a, b int) int { return cmpFloat(x(a), x(b)) })
		out = append(out, row...)
		from = i
	}
	return out
}

// inReading orders a block's segments as they are read, column by column.
func inReading(segs []segment, ids []int) []int {
	if len(ids) < 3 {
		return inLines(segs, ids)
	}
	sizes := make([]float32, len(ids))
	texts := make([]string, len(ids))
	boxes := make([][4]float32, len(ids))
	for i, k := range ids {
		sizes[i], texts[i], boxes[i] = float32(segs[k].size), segs[k].text, segs[k].box
	}
	unit := float64(median32(sizes))
	if unit == 0 {
		unit = 10
	}
	var out []int
	for _, i := range xyCut(boxes, unit, mostlyRTL(texts), nil) {
		out = append(out, ids[i])
	}
	return out
}
