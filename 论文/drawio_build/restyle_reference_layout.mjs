import { readFile, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const inputPath = resolve(process.argv[2]);
const outputPath = resolve(process.argv[3]);

if (!inputPath || !outputPath) {
  throw new Error('Usage: node restyle_reference_layout.mjs <input.drawio> <output.drawio>');
}

const fontSizes = new Map([
  [7, 9.5],
  [8, 10.5],
  [9, 11],
  [10, 12],
  [11, 13],
  [12, 14],
  [13, 15.5],
  [14, 16.5],
  [15, 17.5],
  [16, 19.5],
  [17, 24],
]);

const strokeWidths = new Map([
  [1, 1.8],
  [1.1, 1.8],
  [1.2, 1.8],
  [1.3, 1.9],
  [1.4, 2],
  [1.5, 2.1],
  [2, 2.6],
  [2.3, 3],
]);

const colors = new Map([
  ['#1261F3', '#0B57D0'],
  ['#FF4D00', '#B43A00'],
  ['#188A2E', '#137333'],
  ['#6B20FF', '#5B21B6'],
  ['#FF1E17', '#B91C1C'],
  ['#1559C4', '#0B57D0'],
  ['#087F9A', '#006D77'],
  ['#FF2C83', '#AD1457'],
  ['#2E70D1', '#2F5DA8'],
  ['#707070', '#5F6368'],
]);

let xml = await readFile(inputPath, 'utf8');

// Keep an explicitly selected paper format when the caller provides it.
const pageWidth = process.argv[4];
const pageHeight = process.argv[5];
if (pageWidth && pageHeight) {
  xml = xml.replace(
    /(<mxGraphModel\b[^>]*\bpageWidth=")[^"]+("\s+pageHeight=")[^"]+("[^>]*>)/,
    `$1${pageWidth}$2${pageHeight}$3`,
  );
}

// Restyle only model cells. The locked reference layer remains untouched.
xml = xml.replace(/<mxCell\b[\s\S]*?<\/mxCell>|<mxCell\b[^>]*\/>/g, (cell) => {
  if (/\b(?:id|parent)="reference-(?:layer|label|image)"/.test(cell)) return cell;

  const isModule = /rounded=1;[^\"]*fontFamily=Arial;[^\"]*spacing=4;/.test(cell);
  let updated = cell
    .replace(/fontFamily=Arial/g, 'fontFamily=Helvetica')
    .replace(/fontSize=([0-9.]+)/g, (match, raw) => {
      const mapped = fontSizes.get(Number(raw));
      return mapped === undefined ? match : `fontSize=${mapped}`;
    })
    .replace(/strokeWidth=([0-9.]+)/g, (match, raw) => {
      const mapped = strokeWidths.get(Number(raw));
      return mapped === undefined ? match : `strokeWidth=${mapped}`;
    });

  if (isModule && !/fontStyle=/.test(updated)) {
    updated = updated.replace(/(fontColor=#[0-9A-Fa-f]{6};)/, '$1fontStyle=1;');
  }

  // The projector signature sits inside a narrow box; keep a little breathing room.
  if (/value="\\\(P_\{K\}:/.test(updated)) {
    updated = updated.replace(/fontSize=10\.5/g, 'fontSize=9.5');
  }

  for (const [from, to] of colors) {
    updated = updated.replaceAll(from, to);
  }

  if (/\bendArrow=(?:block|classic);/.test(updated) && !/\bendSize=/.test(updated)) {
    updated = updated.replace(/(\bendFill=[^;]+;)/, '$1endSize=10;');
  }

  return updated;
});

await writeFile(outputPath, xml, 'utf8');
console.log(`RESTYLED=${outputPath}`);
