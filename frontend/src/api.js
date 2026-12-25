const API_URL = globalThis.__SPAMSHIELD_API_URL__ ||
  import.meta.env.VITE_API_BASE_URL ||
  'http://127.0.0.1:8000'

export default API_URL
