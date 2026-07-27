import playwright from 'file:///C:/Users/dy/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/.pnpm/playwright@1.61.1/node_modules/playwright/index.js';
import fs from 'node:fs';

const input = process.argv[2];
const output = process.argv[3];
const scale = Number(process.argv[4] ?? '1.5');
const hideReference = process.argv.includes('--hide-reference');
const onlyLayerArg = process.argv.find((arg) => arg.startsWith('--only-layer='));
const onlyLayer = onlyLayerArg?.slice('--only-layer='.length);
if (!input || !output) {
  throw new Error(
    'Usage: node render_drawio.mjs <input.drawio> <output.png> [scale] '
    + '[--hide-reference] [--only-layer=<layer-id>]',
  );
}
if (!Number.isFinite(scale) || scale <= 0) {
  throw new Error(`Invalid export scale: ${process.argv[4]}`);
}

const browser = await playwright.chromium.launch({
  headless: true,
  executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe',
});

try {
  const page = await browser.newPage({ viewport: { width: 1900, height: 1150 }, deviceScaleFactor: 1 });
  page.on('console', (msg) => console.log('[browser]', msg.type(), msg.text()));
  await page.route('**/model_input.png', async (route) => {
    await route.fulfill({
      status: 200,
      contentType: 'image/png',
      body: fs.readFileSync(new URL('./model_input.png', import.meta.url)),
    });
  });
  await page.exposeFunction('saveDrawioExport', (data) => {
    if (typeof data !== 'string' || !data.startsWith('data:image/png;base64,')) return;
    const bytes = Buffer.from(data.slice(data.indexOf(',') + 1), 'base64');
    fs.writeFileSync(output, bytes);
    console.log(`Saved exported PNG: ${output}`);
  });

  let xml = fs.readFileSync(input, 'utf8');
  const setLayerVisibility = (layerCell, visible) => {
    if (/\bvisible="[^"]*"/.test(layerCell)) {
      return layerCell.replace(/\bvisible="[^"]*"/, `visible="${visible ? 1 : 0}"`);
    }
    return layerCell.replace(/\s*\/>$/, ` visible="${visible ? 1 : 0}" />`);
  };

  if (onlyLayer) {
    let found = false;
    xml = xml.replace(
      /<mxCell\b(?=[^>]*\bparent="0")(?=[^>]*\bid="([^"]+)")[^>]*\/>/g,
      (layerCell, layerId) => {
        if (layerId === onlyLayer) found = true;
        return setLayerVisibility(layerCell, layerId === onlyLayer);
      },
    );
    if (!found) {
      throw new Error(`Layer not found: ${onlyLayer}`);
    }
  }
  if (hideReference) {
    xml = xml.replace(
      /<mxCell\s+id="reference-layer"[^>]*\/?>/,
      (layerCell) => {
        return setLayerVisibility(layerCell, false);
      },
    );
  }
  const encodedXml = JSON.stringify(xml).replace(/</g, '\\u003c');
  const exportScale = JSON.stringify(scale);
  await page.setContent(`<!doctype html>
<html><head><meta charset="utf-8"><style>
html,body{margin:0;width:100%;height:100%;overflow:hidden;background:#fff}
#editor{border:0;width:100%;height:100%}
</style></head><body>
<iframe id="editor" src="https://embed.diagrams.net/?embed=1&ui=min&spin=1&proto=json&libraries=0&math=1"></iframe>
<script>
const xml = ${encodedXml};
const editor = document.getElementById('editor');
window.addEventListener('message', (event) => {
  let msg;
  try { msg = typeof event.data === 'string' ? JSON.parse(event.data) : event.data; } catch { return; }
  if (msg.event === 'init') {
    editor.contentWindow.postMessage(JSON.stringify({action:'load', xml, autosave:0}), '*');
  } else if (msg.event === 'load') {
    document.body.dataset.loaded = '1';
    setTimeout(() => editor.contentWindow.postMessage(JSON.stringify({action:'export', format:'png', scale:${exportScale}, border:12, background:'#ffffff'}), '*'), 4000);
  } else if (msg.event === 'export' && msg.data) {
    window.saveDrawioExport(msg.data);
    document.body.dataset.exported = '1';
  }
});
</script></body></html>`, { waitUntil: 'domcontentloaded' });

  await page.waitForFunction(() => document.body.dataset.loaded === '1', null, { timeout: 120000 });
  try {
    await page.waitForFunction(() => document.body.dataset.exported === '1', null, { timeout: 60000 });
  } catch {
    await page.screenshot({ path: output, fullPage: true });
    console.log(`Export event unavailable; saved editor screenshot: ${output}`);
  }
} finally {
  await browser.close();
}
