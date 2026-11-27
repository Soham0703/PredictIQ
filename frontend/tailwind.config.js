/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        industrial: {
          950: '#070a12',
          900: '#0d1322',
          850: '#11192e',
          800: '#17223b',
          700: '#233355',
          600: '#334873',
          accent: '#06b6d4',
          warn: '#f59e0b',
          danger: '#f43f5e',
          safe: '#10b981'
        }
      },
      fontFamily: {
        mono: ['JetBrains Mono', 'Fira Code', 'Consolas', 'monospace'],
        sans: ['Inter', 'system-ui', 'sans-serif']
      }
    },
  },
  plugins: [],
}
