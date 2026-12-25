const { app, BrowserWindow, dialog, net, protocol } = require('electron')
const { spawn } = require('child_process')
const crypto = require('crypto')
const fs = require('fs')
const http = require('http')
const tcp = require('net')
const path = require('path')
const { pathToFileURL } = require('url')

const APP_SCHEME = 'spamshield'
const APP_ORIGIN = 'spamshield://app'
const API_HOST = '127.0.0.1'
const DEFAULT_API_PORT = 8000

protocol.registerSchemesAsPrivileged([{
  scheme: APP_SCHEME,
  privileges: {
    standard: true,
    secure: true,
    supportFetchAPI: true,
    corsEnabled: true,
  },
}])

app.setName('SpamShield')

let mainWindow
let backendProcess
let apiPort = DEFAULT_API_PORT

function requestHealth(port = apiPort) {
  return new Promise((resolve) => {
    const request = http.get({
      hostname: API_HOST,
      port,
      path: '/api/health',
      timeout: 900,
    }, (response) => {
      let body = ''
      response.setEncoding('utf8')
      response.on('data', (chunk) => { body += chunk })
      response.on('end', () => {
        try {
          const payload = JSON.parse(body)
          resolve(response.statusCode === 200 && payload.service === 'Spam Detection API')
        } catch {
          resolve(false)
        }
      })
    })

    request.on('timeout', () => request.destroy())
    request.on('error', () => resolve(false))
  })
}

function findAvailablePort(preferredPort) {
  return new Promise((resolve, reject) => {
    const server = tcp.createServer()

    function bind(port, canFallback) {
      server.once('error', (error) => {
        if (canFallback && error.code === 'EADDRINUSE') {
          bind(0, false)
        } else {
          reject(error)
        }
      })

      server.once('listening', () => {
        const address = server.address()
        server.close((error) => {
          if (error) reject(error)
          else resolve(address.port)
        })
      })

      server.listen(port, API_HOST)
    }

    bind(preferredPort, true)
  })
}

function delay(milliseconds) {
  return new Promise((resolve) => setTimeout(resolve, milliseconds))
}

function getDesktopSecret() {
  const dataDirectory = app.getPath('userData')
  fs.mkdirSync(dataDirectory, { recursive: true })
  const secretPath = path.join(dataDirectory, 'secret.key')

  if (!fs.existsSync(secretPath)) {
    fs.writeFileSync(secretPath, crypto.randomBytes(48).toString('hex'), { flag: 'wx' })
  }

  return fs.readFileSync(secretPath, 'utf8').trim()
}

async function startBackend() {
  // The packaged desktop app must own its API process. Reusing a development
  // server on port 8000 can fail CORS because that server was started without
  // the SpamShield desktop origin configured.
  if (!app.isPackaged && await requestHealth(DEFAULT_API_PORT)) return

  apiPort = app.isPackaged
    ? await findAvailablePort(DEFAULT_API_PORT)
    : DEFAULT_API_PORT

  const projectRoot = path.resolve(__dirname, '..', '..')
  const dataDirectory = app.getPath('userData')
  const environment = {
    ...process.env,
    SPAMSHIELD_DATA_DIR: dataDirectory,
    SPAMSHIELD_SECRET_KEY: getDesktopSecret(),
    SPAMSHIELD_DESKTOP_ORIGIN: APP_ORIGIN,
    SPAMSHIELD_API_PORT: String(apiPort),
  }

  let command
  let args
  let workingDirectory

  if (app.isPackaged) {
    workingDirectory = path.join(process.resourcesPath, 'backend')
    command = path.join(workingDirectory, 'SpamShieldAPI.exe')
    args = []
  } else {
    workingDirectory = projectRoot
    command = path.join(projectRoot, '.venv', 'Scripts', 'python.exe')
    args = ['-m', 'uvicorn', 'backend:app', '--host', API_HOST, '--port', String(apiPort)]
  }

  if (!fs.existsSync(command)) {
    throw new Error(`Backend executable was not found: ${command}`)
  }

  backendProcess = spawn(command, args, {
    cwd: workingDirectory,
    env: environment,
    windowsHide: true,
    stdio: 'ignore',
  })

  let processError = ''
  backendProcess.on('error', (error) => { processError = error.message })

  const deadline = Date.now() + 30000
  while (Date.now() < deadline) {
    if (await requestHealth(apiPort)) return
    if (backendProcess.exitCode !== null) break
    await delay(400)
  }

  throw new Error(
    processError ||
    `The local API did not become ready on ${API_HOST}:${apiPort}. Close any manually running desktop backend and try again.`
  )
}

function registerAppProtocol() {
  const distributionDirectory = path.join(__dirname, '..', 'dist')

  protocol.handle(APP_SCHEME, (request) => {
    const requestUrl = new URL(request.url)
    const requestedPath = decodeURIComponent(requestUrl.pathname)

    if (requestedPath === '/api-config.js') {
      return new Response(
        `window.__SPAMSHIELD_API_URL__ = ${JSON.stringify(`http://${API_HOST}:${apiPort}`)};`,
        { headers: { 'Content-Type': 'application/javascript; charset=utf-8' } }
      )
    }

    const relativePath = requestedPath.replace(/^[/\\]+/, '') || 'index.html'
    const assetPath = path.resolve(distributionDirectory, relativePath)
    const relativeToDist = path.relative(distributionDirectory, assetPath)

    if (relativeToDist.startsWith('..') || path.isAbsolute(relativeToDist)) {
      return net.fetch(pathToFileURL(path.join(distributionDirectory, 'index.html')).toString())
    }

    const filePath = fs.existsSync(assetPath)
      ? assetPath
      : path.join(distributionDirectory, 'index.html')
    return net.fetch(pathToFileURL(filePath).toString())
  })
}

function createMainWindow() {
  mainWindow = new BrowserWindow({
    title: 'SpamShield',
    width: 1280,
    height: 850,
    minWidth: 760,
    minHeight: 600,
    show: false,
    backgroundColor: '#0b1020',
    autoHideMenuBar: true,
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  })

  mainWindow.webContents.setWindowOpenHandler(() => ({ action: 'deny' }))
  mainWindow.webContents.on('will-navigate', (event, targetUrl) => {
    if (!targetUrl.startsWith(`${APP_ORIGIN}/`)) event.preventDefault()
  })
  mainWindow.once('ready-to-show', () => mainWindow.show())
  mainWindow.on('closed', () => { mainWindow = null })
  return mainWindow.loadURL(`${APP_ORIGIN}/index.html`)
}

app.whenReady().then(async () => {
  registerAppProtocol()
  try {
    await startBackend()
    await createMainWindow()
  } catch (error) {
    dialog.showErrorBox('SpamShield could not start', error.message || String(error))
    app.quit()
  }
})

app.on('before-quit', () => {
  if (backendProcess && backendProcess.exitCode === null) backendProcess.kill()
})

app.on('window-all-closed', () => app.quit())
