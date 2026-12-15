import tailwindcss from '@tailwindcss/vite'
import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'
import { viteSingleFile } from 'vite-plugin-singlefile'

// `npm run build` -> dist/ (served by FastAPI).
// `npm run build:demo` -> dist-demo/index.html, one self-contained file with precomputed
// results (run `python -m backend.export_static` first), for an online preview.
export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss(), ...(mode === 'demo' ? [viteSingleFile()] : [])],
  build: mode === 'demo' ? { outDir: 'dist-demo', assetsInlineLimit: 100_000_000 } : {},
  server: {
    proxy: { '/api': 'http://127.0.0.1:8000' },
  },
}))
