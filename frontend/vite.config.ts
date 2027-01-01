import { fileURLToPath, URL } from "node:url";

import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  // Process-only. Vite does not read this unprefixed switch from .env files.
  define: { "import.meta.env.VOSTAVO_INTERNAL_V5": process.env.VOSTAVO_INTERNAL_V5 === "1" },
  plugins: [react()],
  publicDir: process.env.VOSTAVO_PUBLIC_DIR || "public",
  resolve: {
    alias: {
      "@": fileURLToPath(new URL("./src", import.meta.url)),
      "@locales": fileURLToPath(new URL("../locales", import.meta.url)),
    },
  },
  server: {
    host: "127.0.0.1",
  },
});
