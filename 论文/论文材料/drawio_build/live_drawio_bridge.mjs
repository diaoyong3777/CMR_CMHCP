import { createHash } from 'node:crypto';
import { createServer } from 'node:http';
import { basename, dirname, extname, resolve } from 'node:path';
import { readFile, rename, stat, writeFile } from 'node:fs/promises';
import { watch } from 'node:fs';

const diagramPath = resolve(process.argv[2] || '../论文模型图.drawio');
const port = Number(process.argv[3] || 17840);
const exitWhenIdle = process.argv.includes('--exit-when-idle');
const host = '127.0.0.1';
const diagramName = basename(diagramPath);
const diagramDir = dirname(diagramPath);
const maxBodyBytes = 8 * 1024 * 1024;
const sseClients = new Set();
const idleTimeoutMs = Number(process.env.DRAWIO_IDLE_TIMEOUT_MS || 5000);
const firstConnectionTimeoutMs = Number(process.env.DRAWIO_FIRST_CONNECTION_TIMEOUT_MS || 60000);

let sourceXml = '';
let servedXml = '';
let revision = '';
let watcherTimer = null;
let idleTimer = null;
let firstConnectionTimer = null;
let hadEditorConnection = false;
let shuttingDown = false;

function hash(value) {
  return createHash('sha256').update(value).digest('hex').slice(0, 16);
}

function json(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(body);
}

function validDiagramXml(xml) {
  return typeof xml === 'string'
    && xml.length > 0
    && xml.length <= maxBodyBytes
    && (xml.includes('<mxfile') || xml.includes('<mxGraphModel'));
}

async function inlineLocalImages(xml) {
  // Match only short relative image paths. Embedded data URIs can be several
  // megabytes long; excluding them here keeps live reloads responsive.
  const imagePattern = /image=((?!data:|https?:|file:)[^;\r\n]{1,512}\.(?:png|jpe?g|gif|webp|svg));/gi;
  const matches = [...xml.matchAll(imagePattern)];
  let result = xml;

  for (const match of matches) {
    const relativeName = match[1];
    if (/^(?:data:|https?:|file:)/i.test(relativeName)) continue;

    const candidates = [
      resolve(diagramDir, relativeName),
      resolve(import.meta.dirname, relativeName),
    ];

    let bytes = null;
    let resolvedPath = null;
    for (const candidate of candidates) {
      try {
        bytes = await readFile(candidate);
        resolvedPath = candidate;
        break;
      } catch {
        // Try the next path. The original XML is retained if no image is found.
      }
    }

    if (!bytes) continue;

    const extension = extname(resolvedPath).toLowerCase();
    const mime = extension === '.svg'
      ? 'image/svg+xml'
      : extension === '.jpg' || extension === '.jpeg'
        ? 'image/jpeg'
        : extension === '.gif'
          ? 'image/gif'
          : extension === '.webp'
            ? 'image/webp'
            : 'image/png';
    // Draw.io separates style entries with semicolons, so the data-URI
    // semicolon must be percent-encoded inside the image style value.
    const dataUri = `data:${mime}%3Bbase64,${bytes.toString('base64')}`;
    result = result.replaceAll(`image=${relativeName};`, `image=${dataUri};`);
  }

  return result;
}

async function refreshFromDisk({ notify = true } = {}) {
  const nextSource = await readFile(diagramPath, 'utf8');
  if (!validDiagramXml(nextSource)) {
    throw new Error(`Invalid draw.io XML in ${diagramPath}`);
  }

  const nextRevision = hash(nextSource);
  if (nextRevision === revision) return false;

  sourceXml = nextSource;
  servedXml = await inlineLocalImages(nextSource);
  revision = nextRevision;

  if (notify) {
    for (const client of sseClients) {
      client.write(`event: diagram\ndata: ${JSON.stringify({ revision })}\n\n`);
    }
  }
  return true;
}

async function persistDiagram(xml, expectedRevision) {
  if (!validDiagramXml(xml)) {
    const error = new Error('The editor returned invalid or oversized draw.io XML.');
    error.statusCode = 400;
    throw error;
  }

  await refreshFromDisk({ notify: false });
  if (expectedRevision && expectedRevision !== revision) {
    const error = new Error('The diagram changed on disk; the stale browser save was rejected.');
    error.statusCode = 409;
    throw error;
  }

  if (xml === servedXml || xml === sourceXml) {
    return { revision, unchanged: true };
  }

  const tempPath = `${diagramPath}.live-${process.pid}.tmp`;
  await writeFile(tempPath, xml, 'utf8');
  await rename(tempPath, diagramPath);

  sourceXml = xml;
  servedXml = xml;
  revision = hash(xml);
  // The saving editor receives the new revision in this POST response. Echoing
  // the same change over SSE races that response and makes draw.io execute a
  // full reload, which resets zoom and clears its undo history. Disk-originated
  // edits still notify the browser through refreshFromDisk().
  return { revision, unchanged: false };
}

function readRequestBody(req) {
  return new Promise((resolveBody, rejectBody) => {
    const chunks = [];
    let size = 0;
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > maxBodyBytes) {
        rejectBody(Object.assign(new Error('Request body too large.'), { statusCode: 413 }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => resolveBody(Buffer.concat(chunks).toString('utf8')));
    req.on('error', rejectBody);
  });
}

function editorHtml() {
  return `<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>${diagramName} · Draw.io 实时编辑</title>
  <style>
    html, body { width: 100%; height: 100%; margin: 0; overflow: hidden; background: #f5f7fb; }
    #editor { width: 100%; height: 100%; border: 0; display: block; }
    #status {
      position: fixed; right: 14px; top: 10px; z-index: 10; pointer-events: none;
      padding: 6px 11px; border-radius: 999px; color: #17324d; background: rgba(255,255,255,.94);
      box-shadow: 0 2px 12px rgba(28,48,70,.18); font: 12px/1.2 system-ui, sans-serif;
      transition: opacity .2s ease; opacity: .96;
    }
    #status[data-kind="ok"] { color: #176b37; }
    #status[data-kind="busy"] { color: #815900; }
    #status[data-kind="error"] { color: #b42318; }
  </style>
</head>
<body>
  <iframe id="editor" title="Draw.io editor"
    src="https://embed.diagrams.net/?embed=1&proto=json&spin=1&libraries=1&lang=zh&math=1&noExitBtn=1&saveAndExit=0&modified=unsavedChanges&keepmodified=1">
  </iframe>
  <div id="status" data-kind="busy">正在连接本地图纸…</div>
  <script>
    (() => {
      const frame = document.getElementById('editor');
      const status = document.getElementById('status');
      const editorOrigin = 'https://embed.diagrams.net';
      let currentXml = '';
      let currentRevision = '';
      let editorReady = false;
      let loadInFlight = false;
      let activeLoad = null;
      let queuedLoad = null;
      let reloadTimer = null;
      let loadSequence = 0;

      function setStatus(message, kind = 'ok') {
        status.textContent = message;
        status.dataset.kind = kind;
      }

      function send(message) {
        frame.contentWindow.postMessage(JSON.stringify(message), editorOrigin);
      }

      async function fetchDiagram() {
        const response = await fetch('/api/diagram', { cache: 'no-store' });
        if (!response.ok) throw new Error('读取本地图纸失败');
        return response.json();
      }

      function loadIntoEditor(diagram, reason) {
        const request = { ...diagram, reason };
        if (loadInFlight) {
          queuedLoad = request;
          return;
        }

        loadInFlight = true;
        activeLoad = request;
        currentXml = diagram.xml;
        const sequence = ++loadSequence;
        send({
          action: 'load',
          xml: diagram.xml,
          autosave: 1,
          modified: 'unsavedChanges',
          noExitBtn: 1,
          saveAndExit: 0,
          title: '${diagramName}',
        });
        setStatus(reason || '正在载入图纸…', 'busy');

        clearTimeout(reloadTimer);
        reloadTimer = setTimeout(() => {
          if (sequence !== loadSequence) return;
          // Older editor builds may only accept load immediately after init.
          // Reinitialising the iframe preserves automatic sync without user action.
          editorReady = false;
          loadInFlight = false;
          activeLoad = null;
          queuedLoad = null;
          const nextUrl = new URL(frame.src);
          nextUrl.searchParams.set('reload', String(Date.now()));
          frame.src = nextUrl.toString();
        }, 2500);
      }

      async function saveFromEditor(xml) {
        if (!xml || xml === currentXml) return;
        setStatus('正在保存到本地…', 'busy');
        const response = await fetch('/api/diagram', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json', 'X-Drawio-Live': '1' },
          body: JSON.stringify({ xml, expectedRevision: currentRevision }),
        });

        if (response.status === 409) {
          const latest = await fetchDiagram();
          loadIntoEditor(latest, '检测到并发修改，已保留磁盘最新版');
          return;
        }
        if (!response.ok) throw new Error('写回本地图纸失败');

        const result = await response.json();
        currentXml = xml;
        currentRevision = result.revision;
        setStatus(result.unchanged ? '已同步' : '已自动保存到本地', 'ok');
      }

      window.addEventListener('message', async (event) => {
        if (event.origin !== editorOrigin || event.source !== frame.contentWindow) return;
        let message = event.data;
        if (typeof message === 'string') {
          try { message = JSON.parse(message); } catch { return; }
        }

        try {
          if (message.event === 'init') {
            editorReady = true;
            const diagram = await fetchDiagram();
            currentRevision = diagram.revision;
            loadIntoEditor(diagram, '正在载入本地图纸…');
          } else if (message.event === 'load') {
            clearTimeout(reloadTimer);
            if (activeLoad) {
              currentXml = activeLoad.xml;
              currentRevision = activeLoad.revision;
            }
            loadInFlight = false;
            activeLoad = null;
            setStatus('实时同步已连接', 'ok');
            if (queuedLoad) {
              const next = queuedLoad;
              queuedLoad = null;
              loadIntoEditor(next, next.reason || '正在应用最新修改…');
            }
          } else if (message.event === 'autosave' || message.event === 'save') {
            await saveFromEditor(message.xml);
          } else if (message.error) {
            throw new Error(String(message.error));
          }
        } catch (error) {
          setStatus(error.message || '同步失败', 'error');
        }
      });

      const events = new EventSource('/api/events');
      events.addEventListener('diagram', async (event) => {
        try {
          const update = JSON.parse(event.data);
          if (!editorReady || update.revision === currentRevision) return;
          const latest = await fetchDiagram();
          loadIntoEditor(latest, '正在应用外部修改…');
        } catch (error) {
          setStatus(error.message || '外部同步失败', 'error');
        }
      });
      events.onerror = () => setStatus('本地同步连接中断，正在重连…', 'error');
    })();
  </script>
</body>
</html>`;
}

await stat(diagramPath);
await refreshFromDisk({ notify: false });

const server = createServer(async (req, res) => {
  try {
    const url = new URL(req.url, `http://${req.headers.host || `${host}:${port}`}`);

    if (req.method === 'GET' && url.pathname === '/') {
      const body = editorHtml();
      res.writeHead(200, {
        'Content-Type': 'text/html; charset=utf-8',
        'Content-Length': Buffer.byteLength(body),
        'Cache-Control': 'no-store',
        'Content-Security-Policy': "default-src 'self'; frame-src https://embed.diagrams.net; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'",
        'Referrer-Policy': 'no-referrer',
        'X-Content-Type-Options': 'nosniff',
      });
      res.end(body);
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/health') {
      json(res, 200, { ok: true, diagram: diagramName, revision });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/diagram') {
      await refreshFromDisk({ notify: false });
      json(res, 200, { name: diagramName, revision, xml: servedXml });
      return;
    }

    if (req.method === 'GET' && url.pathname === '/api/events') {
      res.writeHead(200, {
        'Content-Type': 'text/event-stream; charset=utf-8',
        'Cache-Control': 'no-cache, no-transform',
        Connection: 'keep-alive',
      });
      res.write(`event: connected\ndata: ${JSON.stringify({ revision })}\n\n`);
      hadEditorConnection = true;
      clearTimeout(firstConnectionTimer);
      clearTimeout(idleTimer);
      sseClients.add(res);
      req.on('close', () => {
        sseClients.delete(res);
        scheduleIdleShutdown();
      });
      return;
    }

    if (req.method === 'POST' && url.pathname === '/api/diagram') {
      if (req.headers['x-drawio-live'] !== '1') {
        json(res, 403, { error: 'Missing local editor header.' });
        return;
      }
      const raw = await readRequestBody(req);
      const payload = JSON.parse(raw);
      const result = await persistDiagram(payload.xml, payload.expectedRevision);
      json(res, 200, result);
      return;
    }

    json(res, 404, { error: 'Not found.' });
  } catch (error) {
    json(res, error.statusCode || 500, { error: error.message || String(error) });
  }
});

const watcher = watch(diagramDir, { persistent: true }, (_eventType, filename) => {
  if (filename && filename.toString() !== diagramName) return;
  clearTimeout(watcherTimer);
  watcherTimer = setTimeout(() => {
    refreshFromDisk().catch((error) => console.error(error));
  }, 120);
});

server.listen(port, host, () => {
  console.log(`LIVE_DRAWIO_URL=http://${host}:${port}/`);
  console.log(`DIAGRAM_PATH=${diagramPath}`);

  if (exitWhenIdle) {
    // 如果浏览器始终没有连上，也不要把隐藏服务永久留在后台。
    firstConnectionTimer = setTimeout(() => {
      if (!hadEditorConnection) shutdown();
    }, firstConnectionTimeoutMs);
  }
});

function scheduleIdleShutdown() {
  if (!exitWhenIdle || !hadEditorConnection || sseClients.size > 0 || shuttingDown) return;

  clearTimeout(idleTimer);
  // 给页面刷新或 EventSource 短暂重连留出余量，避免编辑过程中误退出。
  idleTimer = setTimeout(() => {
    if (sseClients.size === 0) shutdown();
  }, idleTimeoutMs);
}

function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  clearTimeout(idleTimer);
  clearTimeout(firstConnectionTimer);
  clearTimeout(watcherTimer);
  watcher.close();
  for (const client of sseClients) client.end();
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(1), 2000).unref();
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);
