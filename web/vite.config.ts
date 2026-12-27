import { fileURLToPath, URL } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  base: "./",
  plugins: [
    react(),
    {
      name: "static-content-policy",
      apply: "build",
      transformIndexHtml: () => [{
        tag: "meta",
        attrs: {
          "http-equiv": "Content-Security-Policy",
          content: "default-src 'none'; script-src 'self'; style-src 'self'; worker-src 'self' blob:; "
            + "img-src 'self' data:; font-src 'self'; manifest-src 'self'; base-uri 'none'; form-action 'none'; "
            + "connect-src 'self' https: http://127.0.0.1:* http://localhost:*",
        },
        injectTo: "head-prepend",
      }],
    },
  ],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    fs: { allow: [".", "../examples"] },
  },
  preview: { host: "127.0.0.1", port: 4173, strictPort: true },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    // Cache React independently. The inline worker still runs offline after the page loads.
    rollupOptions: { output: { manualChunks: { react: ["react", "react-dom/client"] } } },
  },
});
