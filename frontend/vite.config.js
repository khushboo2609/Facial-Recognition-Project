import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// Phone / tablet setup (tools/mobile_site.py) sets FACIALIQ_HTTPS=1 and VITE_API_BASE_URL=/api.
// The site is then opened at https://<laptop-ip>:5173 and the web server forwards /api to the
// backend on this computer, so the phone never needs to reach port 8000 and there is no
// "mixed content" blocking. A normal "npm run dev" is unchanged.
const BACKEND = process.env.FACIALIQ_BACKEND || 'http://127.0.0.1:8000'
const proxy = {
  '/api': { target: BACKEND, changeOrigin: true, rewrite: (path) => path.replace(/^\/api/, '') },
}

export default defineConfig(async () => {
  const plugins = [react()]
  if (process.env.FACIALIQ_HTTPS) {
    // Needs: npm install --no-save @vitejs/plugin-basic-ssl (the launcher does this).
    const { default: basicSsl } = await import('@vitejs/plugin-basic-ssl')
    plugins.push(basicSsl())
  }
  return {
    plugins,
    server: { proxy },
    preview: { proxy, host: true, port: 5173, strictPort: true, allowedHosts: true },
  }
})
