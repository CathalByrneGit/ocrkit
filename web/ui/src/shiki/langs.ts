// Narrowed stand-in for "shiki/langs" (aliased in vite.config.ts): only the
// grammars ocrkit highlights get bundled, which keeps the embedded UI small.
export const bundledLanguages = {
  json: () => import("@shikijs/langs/json"),
  jsonc: () => import("@shikijs/langs/jsonc"),
  yaml: () => import("@shikijs/langs/yaml"),
};
export type BundledLanguage = keyof typeof bundledLanguages;
