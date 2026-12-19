package tui

import (
	"image/color"

	"charm.land/lipgloss/v2"
)

// theme mirrors the kit-ui brand tokens (src/lib/brand.json) so the terminal
// UI and the web UI share one palette.
type theme struct {
	text, secondary, muted, border, borderFocus color.Color
	action, success, warning, danger, purple    color.Color
	codeBG                                      string
}

func newTheme(dark bool) theme {
	if dark {
		return theme{
			text: lipgloss.Color("#f2f2f4"), secondary: lipgloss.Color("#b2b7c4"), muted: lipgloss.Color("#9095a3"),
			border: lipgloss.Color("#2a2c35"), borderFocus: lipgloss.Color("#6cb0ff"),
			action: lipgloss.Color("#6cb0ff"), success: lipgloss.Color("#34d399"), warning: lipgloss.Color("#fbbf24"),
			danger: lipgloss.Color("#f87171"), purple: lipgloss.Color("#a78bfa"), codeBG: "#14151a",
		}
	}
	return theme{
		text: lipgloss.Color("#17191c"), secondary: lipgloss.Color("#42454c"), muted: lipgloss.Color("#5a5d64"),
		border: lipgloss.Color("#d0d0ca"), borderFocus: lipgloss.Color("#1d4ed8"),
		action: lipgloss.Color("#1d4ed8"), success: lipgloss.Color("#047454"), warning: lipgloss.Color("#a64b08"),
		danger: lipgloss.Color("#b91c1c"), purple: lipgloss.Color("#7c3aed"), codeBG: "#ecece8",
	}
}

func (t theme) fg(c color.Color) lipgloss.Style { return lipgloss.NewStyle().Foreground(c) }
func (t theme) bold(c color.Color) lipgloss.Style {
	return lipgloss.NewStyle().Foreground(c).Bold(true)
}
func (t theme) tabOn() lipgloss.Style {
	return lipgloss.NewStyle().Bold(true).Foreground(t.action).Underline(true).Padding(0, 1)
}
func (t theme) tabOff() lipgloss.Style { return lipgloss.NewStyle().Foreground(t.muted).Padding(0, 1) }
