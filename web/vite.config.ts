import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Dev: the Python API runs on :8000 (python -m ui.app); Vite proxies /api to it.
export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': 'http://127.0.0.1:8000' } },
})
