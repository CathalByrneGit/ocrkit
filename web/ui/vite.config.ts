import { svelte } from "@sveltejs/vite-plugin-svelte";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const local = (p: string) => fileURLToPath(new URL(p, import.meta.url));

// The built UI goes to ../static, which the Go server embeds.
export default defineConfig({
  plugins: [svelte()],
  resolve: {
    alias: [
      // kit-ui's highlighter offers every shiki grammar and theme as a lazy
      // chunk (~10 MB); ocrkit only needs a few.
      { find: /^shiki\/langs$/, replacement: local("./src/shiki/langs.ts") },
      { find: /^shiki\/themes$/, replacement: local("./src/shiki/themes.ts") },
    ],
  },
  base: "./",
  build: { outDir: "../static", emptyOutDir: true, chunkSizeWarningLimit: 2000 },
  server: { proxy: { "/api": "http://127.0.0.1:8080" } },
});
