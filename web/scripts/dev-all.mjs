import { spawn } from 'node:child_process'
import { createServer } from 'node:net'

const root = new URL('../../', import.meta.url)
const rootPath = decodeURIComponent(root.pathname)

async function findAvailablePort(start) {
  for (let port = start; port < 65_536; port += 1) {
    const available = await new Promise((resolve) => {
      const server = createServer()
      server.once('error', () => resolve(false))
      server.listen(port, '127.0.0.1', () => {
        server.close(() => resolve(true))
      })
    })
    if (available) return port
  }
  throw new Error(`No available local port found starting at ${start}.`)
}

const [apiPort, webPort] = await Promise.all([
  findAvailablePort(8000),
  findAvailablePort(5173),
])

console.log('Starting Lacuna API and web UI.')
console.log(`UI:  http://127.0.0.1:${webPort}`)
console.log(`API: http://127.0.0.1:${apiPort}`)
console.log('Press Ctrl+C to stop both services.\n')

const processes = [
  spawn(
    'uv',
    [
      'run',
      '--no-sync',
      'uvicorn',
      'agent_harness.web.app:app',
      '--host',
      '127.0.0.1',
      '--port',
      String(apiPort),
    ],
    { cwd: rootPath, stdio: 'inherit' },
  ),
  spawn(
    'npm',
    [
      'run',
      'dev',
      '--',
      '--host',
      '127.0.0.1',
      '--port',
      String(webPort),
      '--strictPort',
      '--bypass-lock',
    ],
    {
      cwd: new URL('../', import.meta.url),
      stdio: 'inherit',
      env: { ...process.env, LACUNA_API_PORT: String(apiPort) },
    },
  ),
]

let stopping = false

function stopAll(signal) {
  if (stopping) return
  stopping = true
  for (const child of processes) {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill(signal)
    }
  }
  const forceStop = setTimeout(() => {
    for (const child of processes) {
      if (child.exitCode === null && child.signalCode === null) {
        child.kill('SIGKILL')
      }
    }
  }, 3000)
  forceStop.unref()
}

for (const child of processes) {
  child.on('error', (error) => {
    console.error(`Could not start ${child.spawnfile}: ${error.message}`)
    process.exitCode = 1
    stopAll('SIGTERM')
  })
  child.on('exit', (code) => {
    if (!stopping) {
      process.exitCode = code ?? 1
      stopAll('SIGTERM')
    }
  })
}

process.on('SIGINT', () => {
  process.exitCode = 130
  stopAll('SIGINT')
})
process.on('SIGTERM', () => {
  process.exitCode = 143
  stopAll('SIGTERM')
})
