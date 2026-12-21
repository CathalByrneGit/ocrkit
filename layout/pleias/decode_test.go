package pleias

import (
	"math"
	"path/filepath"
	"reflect"
	"strconv"
	"testing"
)

func fixtureOutputs(t *testing.T, fx *fixture) *outputs {
	return &outputs{
		Same: fx.mat(t, "same"), Cell: fx.mat(t, "cell"), Row: fx.mat(t, "row"), Col: fx.mat(t, "col"),
		Cls: fx.mat(t, "cls"), CSpan: fx.mat(t, "cspan"), RSpan: fx.mat(t, "rspan"),
	}
}

// samePartition says whether two labellings over idx group the same items.
func samePartition(idx []int, a, b func(i int) int) bool {
	ab, ba := map[int]int{}, map[int]int{}
	for _, i := range idx {
		x, y := a(i), b(i)
		if v, ok := ab[x]; ok && v != y {
			return false
		}
		if v, ok := ba[y]; ok && v != x {
			return false
		}
		ab[x], ba[y] = y, x
	}
	return true
}

func strMap(m map[string]int) func(int) int {
	return func(i int) int { return m[strconv.Itoa(i)] }
}

func TestDecodeMatchesReference(t *testing.T) {
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		ls := prepare(fx.ocrLines())
		o := fixtureOutputs(t, fx)
		all := make([]int, len(ls))
		for i := range all {
			all[i] = i
		}
		if got := argmax(o.Cls); !reflect.DeepEqual(got, fx.Cls) {
			t.Errorf("%s: cls %v, want %v", name, got, fx.Cls)
		}
		grp := unionGroups(o.Same)
		if !samePartition(all, func(i int) int { return grp[i] }, func(i int) int { return fx.Grp[i] }) {
			t.Errorf("%s: element groups %v, want %v", name, grp, fx.Grp)
		}
		cg := cellGroups(ls, o)
		if !samePartition(all, func(i int) int { return cg[i] }, func(i int) int { return fx.CellG[i] }) {
			t.Errorf("%s: cell groups %v, want %v", name, cg, fx.CellG)
		}
		tabs := decode(ls, o)
		if len(tabs) != len(fx.Tables) {
			t.Fatalf("%s: %d tables, want %d", name, len(tabs), len(fx.Tables))
		}
		for k, tb := range tabs {
			ft := fx.Tables[k]
			if !reflect.DeepEqual(tb.Idx, ft.Idx) {
				t.Errorf("%s table %d: idx %v, want %v", name, k, tb.Idx, ft.Idx)
				continue
			}
			if !samePartition(tb.Idx, func(i int) int { return tb.RowG[i] }, strMap(ft.RowG)) {
				t.Errorf("%s table %d: rows %v, want %v", name, k, tb.RowG, ft.RowG)
			}
			if !samePartition(tb.Idx, func(i int) int { return tb.ColG[i] }, strMap(ft.ColG)) {
				t.Errorf("%s table %d: cols %v, want %v", name, k, tb.ColG, ft.ColG)
			}
			for _, i := range tb.Idx {
				if tb.CellG[i] != cg[i] {
					t.Errorf("%s table %d: cell group of %d", name, k, i)
				}
				if tb.Head[i] != (fx.Cls[i] == clsTableHeader) {
					t.Errorf("%s table %d: header flag of %d", name, k, i)
				}
				if tb.CSpan[i] != strMap(ft.CSpan)(i) || tb.RSpan[i] != strMap(ft.RSpan)(i) {
					t.Errorf("%s table %d: spans of %d", name, k, i)
				}
			}
		}
	}
}

func TestStrictGroups(t *testing.T) {
	p := [][]float32{{1, .9, .1}, {.9, 1, .2}, {.1, .2, 1}}
	got := strictGroups(p, []int{0, 1, 2}, func(a, b int) bool { return a < b })
	if !reflect.DeepEqual(got, map[int]int{0: 0, 1: 0, 2: 1}) {
		t.Fatalf("got %v", got)
	}
	half := [][]float32{{1, .5}, {.5, 1}}
	if got := strictGroups(half, []int{0, 1}, func(a, b int) bool { return a < b }); got[0] == got[1] {
		t.Fatal("a mean of exactly 0.5 joined a group")
	}
}

func loadModel(t *testing.T) *Model {
	t.Helper()
	dir := modelDir(t)
	m, err := Load(filepath.Join(dir, "rel2.onnx"), filepath.Join(dir, "rel2_gemb.npy"))
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func TestRel2MatchesReference(t *testing.T) {
	m := loadModel(t)
	for _, name := range fixtureNames {
		fx := loadFixture(t, name)
		f := make([][]float32, len(fx.Feats))
		ge := make([][]float32, len(fx.GE))
		for i := range f {
			f[i] = make([]float32, len(fx.Feats[i]))
			for k, v := range fx.Feats[i] {
				f[i][k] = float32(v)
			}
			ge[i] = make([]float32, len(fx.GE[i]))
			for k, v := range fx.GE[i] {
				ge[i][k] = float32(v)
			}
		}
		o, err := m.run(f, ge, nil)
		if err != nil {
			t.Fatal(err)
		}
		want := fixtureOutputs(t, fx)
		for _, c := range []struct {
			n    string
			g, w [][]float32
		}{{"same", o.Same, want.Same}, {"cell", o.Cell, want.Cell}, {"row", o.Row, want.Row}, {"col", o.Col, want.Col},
			{"cls", o.Cls, want.Cls}, {"cspan", o.CSpan, want.CSpan}, {"rspan", o.RSpan, want.RSpan}} {
			for i := range c.w {
				for k := range c.w[i] {
					if d := math.Abs(float64(c.g[i][k] - c.w[i][k])); d > 1e-3*math.Max(1, math.Abs(float64(c.w[i][k]))) {
						t.Fatalf("%s %s[%d][%d]: got %v want %v", name, c.n, i, k, c.g[i][k], c.w[i][k])
					}
				}
			}
		}
	}
}
