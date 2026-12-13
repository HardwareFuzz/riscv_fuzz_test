import { fileURLToPath, URL } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

function vendorChunkName(id: string): string | undefined {
  if (!id.includes('node_modules')) {
    return undefined
  }

  const packagePath = id.split('node_modules/')[1]
  if (!packagePath) {
    return 'vendor'
  }

  const segments = packagePath.split('/')
  const packageName = segments[0]?.startsWith('@')
    ? segments.slice(0, 2).join('/')
    : segments[0]

  if (packageName === 'react' || packageName === 'react-dom' || packageName === 'scheduler') {
    return 'vendor-react'
  }

  if (packageName === 'antd') {
    const area = segments[1]
    const feature = segments[2]
    if (area === 'es' || area === 'lib') {
      if (!feature || feature === 'style' || feature === '_util') {
        return 'vendor-antd-core'
      }
      return `vendor-antd-${feature}`
    }
    return 'vendor-antd-core'
  }

  if (packageName.startsWith('@ant-design/')) {
    return `vendor-${packageName.replace(/[@/]/g, '-')}`
  }

  if (packageName.startsWith('rc-')) {
    return `vendor-${packageName}`
  }

  return `vendor-${packageName.replace(/[@/]/g, '-')}`
}

export default defineConfig({
  plugins: [react()],
  build: {
    rollupOptions: {
      output: {
        manualChunks: vendorChunkName,
      },
    },
  },
  resolve: {
    alias: {
      '@': fileURLToPath(new URL('./src', import.meta.url)),
    },
  },
  server: {
    port: 5174,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8333',
        changeOrigin: true,
      },
    },
  },
})
