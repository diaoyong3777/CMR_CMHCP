import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const diagramPath = resolve(process.argv[2]);
if (!diagramPath) {
  throw new Error('Usage: node restyle_loss_markers_and_panel_c.mjs <diagram.drawio>');
}

let xml = await readFile(diagramPath, 'utf8');
if (!xml.includes('<mxGraphModel') || !xml.includes('loss-editable-layer')) {
  throw new Error('The expected editable loss layer was not found.');
}

const ox = 169;
const oy = 850;
const scale = 1316 / 1798;
const X = (value) => round(ox + value * scale);
const Y = (value) => round(oy + value * scale);
const S = (value) => round(value * scale);

const anchorStyle = [
  'ellipse',
  'whiteSpace=wrap',
  'html=1',
  'aspect=fixed',
  'strokeColor=none',
  'strokeWidth=1.8',
  'fillColor=#0B57D0',
  'container=0',
  'fontFamily=Helvetica',
].join(';') + ';';

const positiveStyle = [
  'ellipse',
  'whiteSpace=wrap',
  'html=1',
  'aspect=fixed',
  'strokeColor=none',
  'strokeWidth=1.8',
  'fillColor=light-dark(#00A63C,#00A63C)',
  'container=0',
  'fontFamily=Helvetica',
].join(';') + ';';

const negativeStyle = [
  'ellipse',
  'whiteSpace=wrap',
  'html=1',
  'aspect=fixed',
  'strokeColor=none',
  'strokeWidth=1.8',
  'fillColor=light-dark(#3F3F3F,#3F3F3F)',
  'container=0',
  'fontFamily=Helvetica',
].join(';') + ';';

const hardOuterStyle = [
  'ellipse',
  'whiteSpace=wrap',
  'html=1',
  'aspect=fixed',
  'strokeColor=light-dark(#ff0000,#ffacac)',
  'strokeWidth=2.6',
  'fillColor=none',
  'container=0',
  'fontColor=#FFFFFF',
  'fontFamily=Helvetica',
].join(';') + ';';

const hardInnerStyle = [
  'ellipse',
  'whiteSpace=wrap',
  'html=1',
  'aspect=fixed',
  'strokeColor=none',
  'strokeWidth=2.6',
  'fillColor=light-dark(#FF1010,#FF1010)',
  'container=0',
  'fontColor=#FFFFFF',
  'fontFamily=Helvetica',
].join(';') + ';';

let changedCells = 0;

function round(value) {
  return Math.round(value * 100) / 100;
}

function escapeRegex(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
}

function updateCell(suffix, updater) {
  const pattern = new RegExp(
    `<mxCell id="loss-[^"]*-${escapeRegex(suffix)}"[^>]*>[\\s\\S]*?<\\/mxCell>`,
  );
  const match = xml.match(pattern);
  if (!match) throw new Error(`Cell not found: ${suffix}`);
  xml = xml.replace(pattern, updater(match[0]));
  changedCells += 1;
}

function setStyle(suffix, style) {
  updateCell(suffix, (cell) => (
    cell.replace(/\bstyle="[^"]*"/, `style="${style}"`)
  ));
}

function setVisible(suffix, visible) {
  updateCell(suffix, (cell) => {
    if (/\bvisible="[^"]*"/.test(cell)) {
      return cell.replace(/\bvisible="[^"]*"/, `visible="${visible ? 1 : 0}"`);
    }
    return cell.replace(
      /(<mxCell\b[^>]*)(>)/,
      `$1 visible="${visible ? 1 : 0}"$2`,
    );
  });
}

function setVertexGeometry(suffix, { x, y, width, height }) {
  updateCell(suffix, (cell) => (
    cell.replace(
      /<mxGeometry\b[^>]*\/>/,
      `<mxGeometry x="${round(x)}" y="${round(y)}" width="${round(width)}" height="${round(height)}" as="geometry" />`,
    )
  ));
}

function setCenteredGeometry(suffix, center, diameter) {
  setVertexGeometry(suffix, {
    x: X(center[0]) - diameter / 2,
    y: Y(center[1]) - diameter / 2,
    width: diameter,
    height: diameter,
  });
}

function setEdgePoints(suffix, source, target) {
  updateCell(suffix, (cell) => (
    cell
      .replace(
        /<mxPoint\b[^>]*\bas="sourcePoint"\s*\/>/,
        `<mxPoint x="${X(source[0])}" y="${Y(source[1])}" as="sourcePoint" />`,
      )
      .replace(
        /<mxPoint\b[^>]*\bas="targetPoint"\s*\/>/,
        `<mxPoint x="${X(target[0])}" y="${Y(target[1])}" as="targetPoint" />`,
      )
  ));
}

function reparentCellById(id, fromParent, toParent) {
  const alreadyReparented = new RegExp(
    `<mxCell id="${escapeRegex(id)}"[^>]*\\bparent="${escapeRegex(toParent)}"`,
  );
  if (alreadyReparented.test(xml)) return;

  const pattern = new RegExp(
    `(<mxCell id="${escapeRegex(id)}"[^>]*\\bparent=")${escapeRegex(fromParent)}(")`,
  );
  if (!pattern.test(xml)) throw new Error(`Cell not found for reparenting: ${id}`);
  xml = xml.replace(pattern, `$1${toParent}$2`);
  changedCells += 1;
}

// Match the model figure's marker vocabulary.
for (const suffix of ['a-anchor', 'c-anchor', 'legend-anchor']) {
  setStyle(suffix, anchorStyle);
}
for (const suffix of ['a-p', 'c-positive', 'legend-positive']) {
  setStyle(suffix, positiveStyle);
}
for (const suffix of [
  'a-n1',
  'a-n2',
  'c-neg1',
  'c-neg2',
  'legend-negative',
]) {
  setStyle(suffix, negativeStyle);
}

for (const prefix of [
  'a-h1',
  'a-h2',
  'c-hard1',
  'c-hard2',
]) {
  setStyle(`${prefix}-outer`, hardOuterStyle);
  setStyle(`${prefix}-middle`, hardInnerStyle);
  setVisible(`${prefix}-center`, false);
}

// The legend's hard-positive marker was already copied from the model figure
// in the web editor. Keep that exact native group and place it on the loss
// layer so layer toggling remains correct.
reparentCellById('7JY15JMemGpbSHmspELI-234', '1', 'loss-editable-layer');

// Panel (c): anchor in the upper-left, with relative distances preserving the
// ordering illustrated in panel (a).
const points = {
  anchor: [1360, 190],
  positive: [1390, 225],
  hard2: [1490, 255],
  hard1: [1545, 385],
  neg2: [1410, 300],
  neg1: [1535, 185],
};

const ordinaryDiameter = S(22);
const hardOuterDiameter = S(24);
const hardInnerDiameter = round(hardOuterDiameter * 0.596);

setCenteredGeometry('c-anchor', points.anchor, ordinaryDiameter);
setCenteredGeometry('c-positive', points.positive, ordinaryDiameter);
setCenteredGeometry('c-neg1', points.neg1, ordinaryDiameter);
setCenteredGeometry('c-neg2', points.neg2, ordinaryDiameter);

for (const key of ['hard1', 'hard2']) {
  setCenteredGeometry(`c-${key}-outer`, points[key], hardOuterDiameter);
  setCenteredGeometry(`c-${key}-middle`, points[key], hardInnerDiameter);
  setCenteredGeometry(`c-${key}-center`, points[key], 0.1);
}

setVertexGeometry('c-anchor-label', {
  x: X(1312),
  y: Y(168),
  width: S(42),
  height: S(40),
});
setVertexGeometry('c-positive-label', {
  x: X(1392),
  y: Y(220),
  width: S(54),
  height: S(38),
});
setVertexGeometry('c-hard2-label', {
  x: X(1458),
  y: Y(210),
  width: S(64),
  height: S(38),
});
setVertexGeometry('c-hard1-label', {
  x: X(1508),
  y: Y(342),
  width: S(68),
  height: S(40),
});
setVertexGeometry('c-neg1-label', {
  x: X(1542),
  y: Y(185),
  width: S(64),
  height: S(38),
});
setVertexGeometry('c-neg2-label', {
  x: X(1367),
  y: Y(290),
  width: S(64),
  height: S(38),
});

setEdgePoints('c-hard1-pull', [1537, 376], [1371, 199]);
setEdgePoints('c-hard2-pull', [1481, 250], [1372, 196]);
setEdgePoints('c-neg1-push', [1544, 181], [1611, 155]);
setEdgePoints('c-neg2-push', [1408, 309], [1377, 407]);
setEdgePoints('c-positive-link', [1368, 199], [1382, 217]);

const tempPath = `${diagramPath}.loss-markers-${process.pid}.tmp`;
await writeFile(tempPath, xml, 'utf8');
try {
  await rename(tempPath, diagramPath);
} catch (error) {
  if (error?.code !== 'EPERM' && error?.code !== 'EEXIST') throw error;
  await writeFile(diagramPath, xml, 'utf8');
  await rm(tempPath, { force: true });
}

console.log(`CELLS_UPDATED=${changedCells}`);
console.log(`DIAGRAM_UPDATED=${diagramPath}`);
