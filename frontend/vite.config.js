import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Production: the API container serves the build at /app/ (same origin, no CORS).
// Dev (`make ui-dev`): the dev server proxies API calls to the running API container.
const api = process.env.API_URL || "http://localhost:8000";
const proxied = ["/ask", "/search", "/graph", "/health", "/transcribe", "/feedback"];

export default defineConfig({
  base: "/app/",
  plugins: [react()],
  server: { port: 5173, proxy: Object.fromEntries(proxied.map((p) => [p, api])) },
  test: { environment: "node" },
});
