import { fileURLToPath } from "node:url";
import { defineConfig, searchForWorkspaceRoot } from "vite";
import react from "@vitejs/plugin-react-swc";
import tailwindcss from "@tailwindcss/vite";

// https://vite.dev/config/
export default defineConfig({
  resolve: {
    // Keep in sync with the paths in tsconfig.app.json.
    // On Windows, vite-tsconfig-paths can't be used, since the path Bazel runs vite from (C:/users/...)
    // and the one vite resolves the files to (C:/Users/...) do not match.
    alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) },
  },
  define: {
    __JSLUCID_PATH__: "'./jslucid.js'",
  },
  plugins: [react(), tailwindcss()],
  base: "./",
  server: {
    fs: {
      allow: [
        searchForWorkspaceRoot(process.cwd()),
        `path/to/bazel-out/k8-opt/bin/bindings/jslucid/jslucid.wasm`,
      ],
    },
    proxy: {
      "/api": {
        target: "http://localhost:3661",
        changeOrigin: true,
        secure: false,
      },
    },
  },
});
