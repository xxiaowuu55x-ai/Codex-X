import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  clearScreen: false,
  server: {
    port: 1420,
    strictPort: true,
    host: "127.0.0.1",
    watch: {
      ignored: ["**/src-tauri/**"],
    },
  },
  build: {
    // P2-15: the initial bundle only carries dashboard + sessions (see
    // main.tsx lazy tabs). Lazy tabs arrive as separate chunks; warn only
    // when a single chunk grows past 800 kB.
    chunkSizeWarningLimit: 800,
    rollupOptions: {
      output: {
        manualChunks: {
          // Shared by every chunk; keeping React out of the page chunks
          // avoids duplicating it in each lazy tab.
          "react-vendor": ["react", "react-dom"],
        },
      },
    },
  },
});
