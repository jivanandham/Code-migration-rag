import react from "@vitejs/plugin-react";
import { readFileSync } from "node:fs";
import { defineConfig, type Plugin } from "vite";

/** The font licence has to travel with the fonts */
const fontLicence: Plugin = {
  name: "font-licence",
  generateBundle() {
    const source = readFileSync("node_modules/@fontsource-variable/atkinson-hyperlegible-next/LICENSE", "utf8");
    this.emitFile({ type: "asset", fileName: "licences/fonts.txt", source });
  },
};

// The build ships inside the Python package, so `mig ui` works without Node.
export default defineConfig({
  plugins: [react(), fontLicence],
  build: { outDir: "../src/migrator/ui/static", emptyOutDir: true, assetsInlineLimit: 0, license: { fileName: "licences/libraries.md" } },
});
