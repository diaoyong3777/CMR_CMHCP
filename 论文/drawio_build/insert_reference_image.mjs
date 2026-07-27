import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const diagramPath = resolve(process.argv[2]);
const imagePath = resolve(process.argv[3]);

if (!diagramPath || !imagePath) {
  throw new Error('Usage: node insert_reference_image.mjs <diagram.drawio> <reference.png>');
}

let xml = await readFile(diagramPath, 'utf8');
const image = await readFile(imagePath);
const newline = xml.includes('\r\n') ? '\r\n' : '\n';

if (!xml.includes('<mxGraphModel') || !xml.includes('</root>')) {
  throw new Error('The target is not an uncompressed Draw.io XML document.');
}

// Re-running the script replaces the existing reference cells instead of
// adding duplicates. These IDs are reserved for the live reference layer.
xml = xml
  .replace(/\s*<mxCell id="reference-layer"[^>]*\/>\s*/g, newline)
  .replace(/\s*<mxCell id="reference-label"[\s\S]*?<\/mxCell>\s*/g, newline)
  .replace(/\s*<mxCell id="reference-image"[\s\S]*?<\/mxCell>\s*/g, newline);

const dataUri = `data:image/png%3Bbase64,${image.toString('base64')}`;
const pageHeightMatch = xml.match(/<mxGraphModel[^>]*\bpageHeight="([0-9.]+)"/);
const mainPageHeight = pageHeightMatch ? Number(pageHeightMatch[1]) : 1435;
const referenceLabelY = mainPageHeight + 15;
const referenceImageY = mainPageHeight + 70;
const referenceCells = [
  '        <mxCell id="reference-layer" parent="0" value="Reference (hide before export)" style="locked=1;" visible="1" />',
  '        <mxCell id="reference-label" parent="reference-layer" value="REFERENCE — hide the Reference layer before final export" vertex="1" connectable="0" style="text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;whiteSpace=wrap;fontFamily=Helvetica;fontSize=31;fontStyle=1;fontColor=#4B5563;locked=1;">',
  `          <mxGeometry x="5" y="${referenceLabelY}" width="1682" height="45" as="geometry" />`,
  '        </mxCell>',
  `        <mxCell id="reference-image" parent="reference-layer" value="" vertex="1" connectable="0" style="shape=image;imageAspect=1;aspect=fixed;image=${dataUri};strokeColor=#6B7280;strokeWidth=1.8;locked=1;">`,
  `          <mxGeometry x="5" y="${referenceImageY}" width="1682" height="923" as="geometry" />`,
  '        </mxCell>',
].join(newline);

xml = xml.replace(
  /([ \t]*<\/root>)/,
  `${referenceCells}${newline}$1`,
);

const tempPath = `${diagramPath}.reference-${process.pid}.tmp`;
await writeFile(tempPath, xml, 'utf8');
try {
  await rename(tempPath, diagramPath);
} catch (error) {
  // The live Edge bridge may briefly hold the destination open on Windows.
  // A direct rewrite keeps the active editor in sync without requiring it to close.
  if (error?.code !== 'EPERM' && error?.code !== 'EEXIST') throw error;
  await writeFile(diagramPath, xml, 'utf8');
  await rm(tempPath, { force: true });
}

console.log(`REFERENCE_IMAGE_ADDED=${imagePath}`);
console.log(`DIAGRAM_UPDATED=${diagramPath}`);
