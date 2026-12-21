package pleias

import (
	"math"
	"sort"
)

// outputs are rel2's predictions for one page, batch dimension dropped.
type outputs struct {
	Same, Cell, Row, Col [][]float32 // [n][n] logits
	Cls                  [][]float32 // [n][25]
	CSpan, RSpan         [][]float32 // [n][3], [n][2]
	Succ                 [][]float32 // [n][n+1] logits; column n ends a chain
	Start                []float32   // [n] logits
	Before               [][]float32 // [n][n] logits: i reads before j
}

// tableIn is one table element and its groups, keyed by line position.
type tableIn struct {
	Idx          []int
	RowG, ColG   map[int]int
	CellG        map[int]int
	Head         map[int]bool
	CSpan, RSpan map[int]int
}

func sigmoid(x float32) float32 {
	v := math.Min(math.Max(float64(x), -40), 40)
	return float32(1 / (1 + math.Exp(-v)))
}

func sigm(m [][]float32) [][]float32 {
	out := make([][]float32, len(m))
	for i, r := range m {
		out[i] = make([]float32, len(r))
		for j, v := range r {
			out[i][j] = sigmoid(v)
		}
	}
	return out
}

// sym returns 0.5 * (a + aᵀ).
func sym(a [][]float32) [][]float32 {
	out := make([][]float32, len(a))
	for i := range a {
		out[i] = make([]float32, len(a))
		for j := range a {
			out[i][j] = 0.5 * (a[i][j] + a[j][i])
		}
	}
	return out
}

func argmax(m [][]float32) []int {
	out := make([]int, len(m))
	for i, r := range m {
		for k, v := range r {
			if v > r[out[i]] {
				out[i] = k
			}
		}
	}
	return out
}

// unionGroups is layout.py's groups: lines whose symmetric same-element
// logit is positive share a group (union-find root).
func unionGroups(same [][]float32) []int {
	n := len(same)
	p := make([]int, n)
	for i := range p {
		p[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		for p[i] != i {
			p[i] = p[p[i]]
			i = p[i]
		}
		return i
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if 0.5*(same[i][j]+same[j][i]) > 0 {
				p[find(i)] = find(j)
			}
		}
	}
	out := make([]int, n)
	for i := range out {
		out[i] = find(i)
	}
	return out
}

// strictGroups is layout.py's strict_groups: lines in key order join the
// group with the highest mean probability above 0.5, else start one.
func strictGroups(prob [][]float32, idx []int, less func(a, b int) bool) map[int]int {
	ord := append([]int(nil), idx...)
	sort.SliceStable(ord, func(a, b int) bool { return less(ord[a], ord[b]) })
	var gs [][]int
	for _, i := range ord {
		best, bg := 0.5, -1
		for g, mem := range gs {
			s := 0.0
			for _, j := range mem {
				s += float64(prob[i][j])
			}
			if m := s / float64(len(mem)); m > best {
				best, bg = m, g
			}
		}
		if bg >= 0 {
			gs[bg] = append(gs[bg], i)
		} else {
			gs = append(gs, []int{i})
		}
	}
	out := map[int]int{}
	for g, mem := range gs {
		for _, i := range mem {
			out[i] = g
		}
	}
	return out
}

func byYX(ls []pline) func(a, b int) bool {
	return func(a, b int) bool {
		if ls[a].BBox.Y0 != ls[b].BBox.Y0 {
			return ls[a].BBox.Y0 < ls[b].BBox.Y0
		}
		return ls[a].BBox.X0 < ls[b].BBox.X0
	}
}

func byXY(ls []pline) func(a, b int) bool {
	return func(a, b int) bool {
		if ls[a].BBox.X0 != ls[b].BBox.X0 {
			return ls[a].BBox.X0 < ls[b].BBox.X0
		}
		return ls[a].BBox.Y0 < ls[b].BBox.Y0
	}
}

// cellGroups groups lines into cells: strict groups over
// min(sym σ(cell), sym σ(row), sym σ(col)), in (y0, x0) order.
func cellGroups(ls []pline, o *outputs) []int {
	ce, ro, co := sym(sigm(o.Cell)), sym(sigm(o.Row)), sym(sigm(o.Col))
	n := len(ls)
	m := make([][]float32, n)
	all := make([]int, n)
	for i := range m {
		all[i] = i
		m[i] = make([]float32, n)
		for j := range m[i] {
			m[i][j] = min(ce[i][j], ro[i][j], co[i][j])
		}
	}
	g := strictGroups(m, all, byYX(ls))
	out := make([]int, n)
	for i := range out {
		out[i] = g[i]
	}
	return out
}

// decode finds the table elements of a page and their row, column and
// cell groups, in order of each table's first line.
func decode(ls []pline, o *outputs) []tableIn {
	n := len(ls)
	cls := argmax(o.Cls)
	grp := unionGroups(o.Same)
	cellg := cellGroups(ls, o)
	cs, rs := argmax(o.CSpan), argmax(o.RSpan)
	rowp, colp := sigm(o.Row), sigm(o.Col)

	var order []int
	by := map[int][]int{}
	for i := 0; i < n; i++ {
		if cls[i] == clsNoise {
			continue
		}
		if _, ok := by[grp[i]]; !ok {
			order = append(order, grp[i])
		}
		by[grp[i]] = append(by[grp[i]], i)
	}
	var out []tableIn
	for _, g := range order {
		idx := by[g]
		// most common class, ties to the one seen first
		count := map[int]int{}
		var seen []int
		for _, i := range idx {
			if count[cls[i]] == 0 {
				seen = append(seen, cls[i])
			}
			count[cls[i]]++
		}
		top := seen[0]
		for _, c := range seen[1:] {
			if count[c] > count[top] {
				top = c
			}
		}
		if top != clsTableCell && top != clsTableHeader {
			continue
		}
		t := tableIn{
			Idx:  idx,
			RowG: strictGroups(rowp, idx, byYX(ls)), ColG: strictGroups(colp, idx, byXY(ls)),
			CellG: map[int]int{}, Head: map[int]bool{}, CSpan: map[int]int{}, RSpan: map[int]int{},
		}
		for _, i := range idx {
			t.CellG[i] = cellg[i]
			t.Head[i] = cls[i] == clsTableHeader
			t.CSpan[i], t.RSpan[i] = cs[i], rs[i]
		}
		out = append(out, t)
	}
	return out
}
