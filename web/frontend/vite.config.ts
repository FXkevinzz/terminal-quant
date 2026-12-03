import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'
import { env } from 'node:process'
import { defineConfig } from 'vite'

export default defineConfig(({ command }) => ({
  plugins: [react(), tailwindcss()],
  server: {
    host: '0.0.0.0',
    proxy: {
      '/api': {
        target: env.VITE_API_PROXY_TARGET ?? 'http://127.0.0.1:8000',
        changeOrigin: true,
      },
    },
  },
  define:
    command === 'build'
      ? { 'process.env.NODE_ENV': JSON.stringify('production') }
      : {},
  build: {
    lib: {
      entry: 'src/dashboard-islands.tsx',
      formats: ['es'],
      fileName: 'dashboard-islands',
      cssFileName: 'dashboard-islands',
    },
    cssCodeSplit: false,
    copyPublicDir: false,
    outDir: 'dist-islands',
  },
}))
