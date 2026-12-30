import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  base: "/gateway/ui/",
  plugins: [react(), tailwindcss()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    proxy: {
      "/gateway/health": "http://127.0.0.1:8000",
      "/gateway/status": "http://127.0.0.1:8000",
      "/gateway/logs": "http://127.0.0.1:8000",
      "/gateway/admin": "http://127.0.0.1:8000",
      "/gateway/demo": "http://127.0.0.1:8000",
      "/gateway/reload-model": "http://127.0.0.1:8000",
    },
  },
});
