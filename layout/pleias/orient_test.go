package pleias

import "testing"

func TestOrientFixtures(t *testing.T) {
	e := testEngine(t)
	for _, name := range engineFixtures {
		if name == "strip" {
			continue
		}
		t.Run(name, func(t *testing.T) {
			g, f := loadEngineFixture(t, name)
			up, rotK, info, _, err := e.orient(normalizeDarkMicrofilm(g))
			if err != nil {
				t.Fatal(err)
			}
			w := f.Orient
			if rotK != w.RotK || info.PageK != w.PageK || info.Flip != w.Flip || info.Lines != w.Lines {
				t.Errorf("rot %d page_k %d flip %v lines %d, want rot %d page_k %d flip %v lines %d",
					rotK, info.PageK, info.Flip, info.Lines, w.RotK, w.PageK, w.Flip, w.Lines)
			}
			if !near(info.PageP, w.PageP, 2e-3) || !near(info.P180Mean, w.P180Mean, 2e-3) || !near(info.P180Share, w.P180Share, 2e-3) {
				t.Errorf("page_p %.4f p180 %.4f/%.4f, want %.4f %.4f/%.4f", info.PageP, info.P180Mean, info.P180Share,
					w.PageP, w.P180Mean, w.P180Share)
			}
			if rotK%2 == 1 && (up.W != g.H || up.H != g.W) {
				t.Errorf("upright page is %dx%d", up.W, up.H)
			}
		})
	}
}
