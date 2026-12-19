// Narrowed stand-in for "shiki/themes": the two themes kit-ui's Markdown uses.
export const bundledThemes = {
  "github-light-default": () => import("@shikijs/themes/github-light-default"),
  "github-dark-default": () => import("@shikijs/themes/github-dark-default"),
};
export type BundledTheme = keyof typeof bundledThemes;
