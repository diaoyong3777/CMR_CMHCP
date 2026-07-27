import { spawn } from 'node:child_process';
import { createServer, request } from 'node:http';
import { mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';

const bridgePath = resolve(import.meta.dirname, 'live_drawio_bridge.mjs');
const workDir = await mkdtemp(join(tmpdir(), 'drawio-live-test-'));
const diagramPath = join(workDir, 'test.drawio');
const port = await new Promise((resolvePort, rejectPort) => {
  const probe = createServer();
  probe.on('error', rejectPort);
  probe.listen(0, '127.0.0.1', () => {
    const address = probe.address();
    probe.close(() => resolvePort(address.port));
  });
});
const baseUrl = `http://127.0.0.1:${port}`;

const xml = (label) => `<mxfile><diagram><mxGraphModel><root><mxCell id="0"/><mxCell id="1" parent="0"/><mxCell id="2" value="${label}" vertex="1" parent="1"><mxGeometry width="100" height="40" as="geometry"/></mxCell></root></mxGraphModel></diagram></mxfile>`;

await writeFile(diagramPath, xml('initial'), 'utf8');
const child = spawn(process.execPath, [bridgePath, diagramPath, String(port)], {
  stdio: ['ignore', 'pipe', 'pipe'],
});

let sseRequest;

try {
  for (let attempt = 0; attempt < 40; attempt += 1) {
    try {
      const response = await fetch(`${baseUrl}/api/health`);
      if (response.ok && (await response.json()).ok === true) break;
    } catch {
      // The bridge may still be starting.
    }
    await new Promise((resolveWait) => setTimeout(resolveWait, 50));
  }

  const initial = await (await fetch(`${baseUrl}/api/diagram`)).json();
  const received = [];
  await new Promise((resolveConnected, rejectConnected) => {
    sseRequest = request(`${baseUrl}/api/events`, (response) => {
      response.setEncoding('utf8');
      response.on('data', (chunk) => {
        received.push(chunk);
        if (received.join('').includes('event: connected')) resolveConnected();
      });
      response.on('error', rejectConnected);
    });
    sseRequest.on('error', rejectConnected);
    sseRequest.end();
  });

  received.length = 0;
  const postResponse = await fetch(`${baseUrl}/api/diagram`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Drawio-Live': '1',
    },
    body: JSON.stringify({ xml: xml('browser-save'), expectedRevision: initial.revision }),
  });
  if (!postResponse.ok) throw new Error(`Browser save failed: ${postResponse.status}`);

  await new Promise((resolveWait) => setTimeout(resolveWait, 350));
  if (received.join('').includes('event: diagram')) {
    throw new Error('Browser-originated save was echoed as an external diagram event.');
  }

  received.length = 0;
  await writeFile(diagramPath, xml('external-edit'), 'utf8');
  await new Promise((resolveWait) => setTimeout(resolveWait, 500));
  if (!received.join('').includes('event: diagram')) {
    throw new Error('External disk edit did not produce a diagram event.');
  }

  console.log('PASS: browser saves do not reload the editor; external edits still notify it.');
} finally {
  sseRequest?.destroy();
  child.kill('SIGTERM');
  await rm(workDir, { recursive: true, force: true });
}
