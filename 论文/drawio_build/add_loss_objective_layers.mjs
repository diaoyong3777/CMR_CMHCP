import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const diagramPath = resolve(process.argv[2]);
const referencePath = resolve(process.argv[3]);

if (!diagramPath || !referencePath) {
  throw new Error(
    'Usage: node add_loss_objective_layers.mjs <diagram.drawio> <loss-reference.png>',
  );
}

let xml = await readFile(diagramPath, 'utf8');
const referenceBytes = await readFile(referencePath);
const newline = xml.includes('\r\n') ? '\r\n' : '\n';

if (!xml.includes('<mxGraphModel') || !xml.includes('</root>')) {
  throw new Error('The target is not an uncompressed Draw.io XML document.');
}

// The script is intentionally idempotent. Only cells with the loss-* prefix
// are replaced; all model-figure objects and their online edits are preserved.
xml = xml
  .replace(/\s*<mxCell id="loss-[^"]+"[^>]*\/>\s*/g, newline)
  .replace(/\s*<mxCell id="loss-[^"]+"[^>]*>[\s\S]*?<\/mxCell>\s*/g, newline);

function setLayerName(source, id, name) {
  const pattern = new RegExp(`<mxCell id="${id}"([^>]*?)\\s*\\/>`);
  return source.replace(pattern, (cell, attributes) => {
    const cleaned = attributes.replace(/\s+value="[^"]*"/g, '');
    return `<mxCell id="${id}"${cleaned} value="${escapeAttr(name)}" />`;
  });
}

function setLayerVisibility(source, id, visible) {
  const pattern = new RegExp(`<mxCell id="${id}"([^>]*?)\\s*\\/>`);
  return source.replace(pattern, (cell, attributes) => {
    const cleaned = attributes.replace(/\s+visible="[^"]*"/g, '');
    return `<mxCell id="${id}"${cleaned} visible="${visible ? 1 : 0}" />`;
  });
}

function setCellGeometry(source, id, { x, y, width, height }) {
  const pattern = new RegExp(
    `(<mxCell id="${id}"[\\s\\S]*?<mxGeometry)[^>]*?\\/>`,
  );
  return source.replace(
    pattern,
    `$1 x="${x}" y="${y}" width="${width}" height="${height}" as="geometry" />`,
  );
}

xml = setLayerName(xml, '1', '01 Model — Editable');
xml = setLayerName(xml, 'reference-layer', '02 Model — Reference');
xml = setLayerVisibility(xml, 'reference-layer', true);
xml = xml.replace(
  /(<mxCell id="reference-label"[^>]*\bvalue=")[^"]*(")/,
  '$1MODEL REFERENCE — hide this layer before final export$2',
);
xml = setCellGeometry(xml, 'reference-label', {
  x: 1600,
  y: 0,
  width: 1360,
  height: 28,
});
xml = setCellGeometry(xml, 'reference-image', {
  x: 1600,
  y: 32,
  width: 1360,
  height: 746.3,
});

// A larger workspace keeps the two editable figures side by side while the
// existing model reference remains available below its editable layer.
xml = xml.replace(
  /(<mxGraphModel\b[^>]*\bpageWidth=")[^"]+("\s+pageHeight=")[^"]+(")/,
  '$13100$21800$3',
);

const LAYER = 'loss-editable-layer';
const REF_LAYER = 'loss-reference-layer';
const BLUE = '#0B4BCB';
const PURPLE = '#6200C7';
const ANCHOR = '#1600F5';
const POSITIVE = '#00A63C';
const HARD = '#FF1010';
const NEGATIVE = '#3E3E3E';
const FORMULA = '#E40055';
const TEXT = '#171717';
const FONT = 'Helvetica';

// The editable figures form the left, top-to-bottom trunk. Their locked
// reference images occupy the aligned right-hand column.
const ox = 169;
const oy = 850;
const referenceOx = 1600;
const referenceOy = 850;
const scale = 1316 / 1798;
const X = (value) => round(ox + value * scale);
const Y = (value) => round(oy + value * scale);
const S = (value) => round(value * scale);

let sequence = 0;
const cells = [];

function round(value) {
  return Math.round(value * 100) / 100;
}

function escapeAttr(value) {
  return String(value)
    .replaceAll('&', '&amp;')
    .replaceAll('"', '&quot;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;');
}

function nextId(name) {
  sequence += 1;
  return `loss-${String(sequence).padStart(3, '0')}-${name}`;
}

function vertex(name, value, x, y, width, height, style, parent = LAYER) {
  const id = nextId(name);
  cells.push(
    `        <mxCell id="${id}" parent="${parent}" value="${escapeAttr(value)}" vertex="1" style="${style}">`,
    `          <mxGeometry x="${round(x)}" y="${round(y)}" width="${round(width)}" height="${round(height)}" as="geometry" />`,
    '        </mxCell>',
  );
  return id;
}

function line(name, x1, y1, x2, y2, style, parent = LAYER) {
  const id = nextId(name);
  cells.push(
    `        <mxCell id="${id}" parent="${parent}" value="" edge="1" style="${style}">`,
    '          <mxGeometry relative="1" as="geometry">',
    `            <mxPoint x="${round(x1)}" y="${round(y1)}" as="sourcePoint" />`,
    `            <mxPoint x="${round(x2)}" y="${round(y2)}" as="targetPoint" />`,
    '          </mxGeometry>',
    '        </mxCell>',
  );
  return id;
}

function text(
  name,
  value,
  x,
  y,
  width,
  height,
  {
    size = 16,
    color = TEXT,
    bold = false,
    align = 'center',
    vertical = 'middle',
    wrap = true,
    rotation = 0,
  } = {},
) {
  const style = [
    'text',
    'html=1',
    'strokeColor=none',
    'fillColor=none',
    `align=${align}`,
    `verticalAlign=${vertical}`,
    `whiteSpace=${wrap ? 'wrap' : 'nowrap'}`,
    'overflow=hidden',
    `fontFamily=${FONT}`,
    `fontSize=${size}`,
    `fontColor=${color}`,
    `fontStyle=${bold ? 1 : 0}`,
    `rotation=${rotation}`,
    'spacing=0',
  ].join(';') + ';';
  return vertex(name, value, x, y, width, height, style);
}

function box(
  name,
  x,
  y,
  width,
  height,
  {
    stroke = BLUE,
    fill = '#FFFFFF',
    strokeWidth = 1.8,
    rounded = true,
    dashed = false,
  } = {},
) {
  const style = [
    `rounded=${rounded ? 1 : 0}`,
    'arcSize=4',
    'whiteSpace=wrap',
    'html=1',
    `strokeColor=${stroke}`,
    `strokeWidth=${strokeWidth}`,
    `fillColor=${fill}`,
    `dashed=${dashed ? 1 : 0}`,
  ].join(';') + ';';
  return vertex(name, '', x, y, width, height, style);
}

function circle(name, cx, cy, diameter, fill, stroke = '#111111', strokeWidth = 1.5) {
  return vertex(
    name,
    '',
    cx - diameter / 2,
    cy - diameter / 2,
    diameter,
    diameter,
    `ellipse;whiteSpace=wrap;html=1;aspect=fixed;fillColor=${fill};strokeColor=${stroke};strokeWidth=${strokeWidth};`,
  );
}

function bullseye(name, cx, cy, diameter = S(32)) {
  circle(`${name}-outer`, cx, cy, diameter, '#FFFFFF', HARD, 2.2);
  circle(`${name}-middle`, cx, cy, diameter * 0.62, '#FFFFFF', HARD, 1.8);
  circle(`${name}-center`, cx, cy, diameter * 0.25, HARD, HARD, 1);
}

function arrow(
  name,
  x1,
  y1,
  x2,
  y2,
  {
    color = BLUE,
    width = 2,
    dashed = false,
    end = 'classic',
    start = 'none',
  } = {},
) {
  return line(
    name,
    x1,
    y1,
    x2,
    y2,
    [
      `strokeColor=${color}`,
      `strokeWidth=${width}`,
      `dashed=${dashed ? 1 : 0}`,
      `startArrow=${start}`,
      `endArrow=${end}`,
      'endFill=1',
      'startFill=1',
      'endSize=9',
      'rounded=0',
      'html=1',
    ].join(';') + ';',
  );
}

function bar(name, centerX, baselineY, width, value, maxHeight, fill) {
  const height = maxHeight * value;
  box(name, centerX - width / 2, baselineY - height, width, height, {
    stroke: '#111111',
    fill,
    strokeWidth: 1.2,
    rounded: false,
  });
}

function panelTitle(name, value, x, width) {
  text(name, value, x, Y(23), width, S(39), {
    size: 21,
    bold: true,
  });
}

// ---------------------------------------------------------------------------
// Workspace layers
// ---------------------------------------------------------------------------

cells.push(
  '        <mxCell id="loss-editable-layer" parent="0" value="03 Loss — Editable" visible="1" />',
  '        <mxCell id="loss-reference-layer" parent="0" value="04 Loss — Reference" style="locked=1;" visible="1" />',
);

const dataUri = `data:image/png%3Bbase64,${referenceBytes.toString('base64')}`;
cells.push(
  `        <mxCell id="loss-reference-label" parent="${REF_LAYER}" value="LOSS REFERENCE — hide this layer before final export" vertex="1" connectable="0" style="text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;whiteSpace=wrap;fontFamily=Helvetica;fontSize=18;fontStyle=1;fontColor=#4B5563;locked=1;">`,
  `          <mxGeometry x="${referenceOx}" y="${referenceOy - 35}" width="${S(1798)}" height="28" as="geometry" />`,
  '        </mxCell>',
  `        <mxCell id="loss-reference-image" parent="${REF_LAYER}" value="" vertex="1" connectable="0" style="shape=image;imageAspect=1;aspect=fixed;image=${dataUri};strokeColor=#6B7280;strokeWidth=1.4;locked=1;">`,
  `          <mxGeometry x="${referenceOx}" y="${referenceOy}" width="${S(1798)}" height="${S(875)}" as="geometry" />`,
  '        </mxCell>',
);

// ---------------------------------------------------------------------------
// Panel frames and transitions
// ---------------------------------------------------------------------------

box('panel-a', X(8), Y(10), S(630), S(792), { stroke: BLUE, strokeWidth: 1.8 });
box('panel-b', X(652), Y(10), S(570), S(792), { stroke: BLUE, strokeWidth: 1.8 });
box('panel-c', X(1233), Y(10), S(555), S(792), { stroke: BLUE, strokeWidth: 1.8 });

panelTitle('title-a', '(a)  Candidate Relations and Difficulty', X(72), S(505));
panelTitle('title-b', '(b)  Hardness-Aware Target Allocation', X(681), S(512));
panelTitle('title-c', '(c)  Effect in Continuous Hash Space', X(1267), S(520));

arrow('transition-a-b', X(603), Y(366), X(660), Y(366), { color: BLUE, width: 2.3 });
text('transition-a-b-label', 'compute<br>target<br>weights', X(596), Y(377), S(72), S(78), {
  size: 10,
  color: BLUE,
  bold: true,
});
arrow('transition-b-c', X(1190), Y(366), X(1247), Y(366), { color: BLUE, width: 2.3 });
text('transition-b-c-label', 'optimize<br><i>L</i><sub>hp</sub>', X(1182), Y(377), S(72), S(64), {
  size: 10,
  color: BLUE,
  bold: true,
});

// ---------------------------------------------------------------------------
// (a) Candidate relations and difficulty
// ---------------------------------------------------------------------------

text('a-legend-title', 'Label overlap', X(28), Y(88), S(165), S(30), {
  size: 15,
  bold: true,
  align: 'left',
});
text('a-legend-positive-icon', '↗', X(28), Y(121), S(30), S(30), {
  size: 20,
  color: POSITIVE,
  bold: true,
});
text('a-legend-positive', 'Share labels', X(64), Y(121), S(160), S(30), {
  size: 15,
  color: POSITIVE,
  bold: true,
  align: 'left',
});
text('a-legend-negative-icon', '×', X(28), Y(157), S(30), S(30), {
  size: 19,
  color: '#111111',
});
text('a-legend-negative', 'No shared labels', X(64), Y(157), S(190), S(30), {
  size: 15,
  align: 'left',
});

text('a-anchor-label', 'Anchor&nbsp; <i>i</i>', X(286), Y(88), S(145), S(37), {
  size: 19,
  color: ANCHOR,
  bold: true,
});
circle('a-anchor', X(357), Y(139), S(28), ANCHOR, ANCHOR, 1.2);

text('a-boundary-title', 'Similarity boundary&nbsp; <i>m</i>', X(205), Y(243), S(305), S(37), {
  size: 18,
  color: ANCHOR,
  bold: true,
});
text('a-boundary-caption', 'illustrated with&nbsp; <i>m</i> = 0.1', X(238), Y(279), S(240), S(29), {
  size: 13,
  color: '#3C3C3C',
});
line(
  'a-boundary-line',
  X(354),
  Y(316),
  X(354),
  Y(512),
  `strokeColor=${ANCHOR};strokeWidth=1.5;dashed=1;dashPattern=4 4;endArrow=none;html=1;`,
);

const candidateY = Y(480);
const axisY = Y(520);
const candidateData = [
  { key: 'h1', x: 76, label: '<i>j</i><sub>h1</sub>', value: '−0.2', kind: 'hard', labelX: 43 },
  { key: 'n1', x: 169, label: '<i>j</i><sub>n1</sub>', value: '−0.1', kind: 'negative', labelX: 137 },
  { key: 'h2', x: 276, label: '<i>j</i><sub>h2</sub>', value: '0.0', kind: 'hard', labelX: 244 },
  { key: 'n2', x: 436, label: '<i>j</i><sub>n2</sub>', value: '0.2', kind: 'negative', labelX: 404 },
  { key: 'p', x: 547, label: '<i>j</i><sub>p</sub>', value: '0.4', kind: 'positive', labelX: 518 },
];

for (const candidate of candidateData) {
  const cx = X(candidate.x);
  const color = candidate.kind === 'hard'
    ? HARD
    : candidate.kind === 'positive'
      ? POSITIVE
      : NEGATIVE;

  if (candidate.kind === 'hard') {
    bullseye(`a-${candidate.key}`, cx, candidateY, S(31));
  } else {
    circle(`a-${candidate.key}`, cx, candidateY, S(22), color, '#111111', 1.3);
  }
  line(
    `a-${candidate.key}-leader`,
    X(candidate.x - 8),
    Y(427),
    X(candidate.x - 2),
    Y(462),
    `strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;`,
  );
  text(
    `a-${candidate.key}-label`,
    candidate.label,
    X(candidate.labelX),
    Y(390),
    S(70),
    S(38),
    { size: 17, color, bold: candidate.kind !== 'negative' },
  );
  line(
    `a-${candidate.key}-tick`,
    cx,
    Y(508),
    cx,
    Y(531),
    `strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;`,
  );
  text(
    `a-${candidate.key}-value`,
    candidate.value,
    X(candidate.x - 31),
    Y(532),
    S(62),
    S(34),
    { size: 15, color },
  );
}

arrow('a-axis', X(28), axisY, X(612), axisY, {
  color: '#111111',
  width: 1.5,
  end: 'classic',
});
line('a-axis-left-tick', X(29), Y(508), X(29), Y(531), 'strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;');
line('a-axis-right-tick', X(608), Y(508), X(608), Y(531), 'strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;');
text('a-axis-left-value', '−1', X(9), Y(532), S(42), S(34), { size: 15 });
text('a-axis-right-value', '1', X(590), Y(532), S(34), S(34), { size: 15 });
text('a-boundary-value', '0.1', X(329), Y(532), S(50), S(34), {
  size: 15,
  color: ANCHOR,
});
text('a-axis-title', 'Candidate cosine similarity to anchor&nbsp; <i>i</i>', X(120), Y(573), S(420), S(38), {
  size: 16,
  bold: true,
});
text(
  'a-similarity-formula',
  '<i>s</i><sub>ij</sub> = cos(<b>h</b><sub>i</sub>, <b>h</b><sub>j</sub>)',
  X(213),
  Y(619),
  S(250),
  S(42),
  { size: 17 },
);
box('a-positive-set-box', X(51), Y(687), S(508), S(86), {
  stroke: FORMULA,
  strokeWidth: 1.6,
});
text(
  'a-positive-set-formula',
  '<i>P</i>(<i>i</i>) = { <i>j</i> ∈ {1,…,<i>B</i>} \\ {<i>i</i>} | <b>c</b><sub>i</sub><sup>T</sup><b>c</b><sub>j</sub> &gt; 0 }',
  X(65),
  Y(700),
  S(480),
  S(58),
  { size: 16 },
);

// ---------------------------------------------------------------------------
// (b) Hardness-aware target allocation
// ---------------------------------------------------------------------------

text(
  'b-softmax-formula',
  '<i>p</i><sub>ij</sub> = softmax<sub>j</sub>(<i>s</i><sub>ij</sub>/<i>τ</i>)',
  X(700),
  Y(80),
  S(275),
  S(45),
  { size: 17 },
);
text(
  'b-example-label',
  'Illustrative example: <i>τ</i> = 0.4',
  X(970),
  Y(82),
  S(220),
  S(40),
  { size: 13, color: '#3C3C3C' },
);
text('b-current-label', 'Current {<i>p</i><sub>ij</sub>}', X(670), Y(141), S(130), S(35), {
  size: 15,
  bold: true,
  align: 'left',
});

const currentBaseline = Y(261);
const barCenters = [810, 897, 980, 1060, 1145];
const currentValues = [0.09, 0.12, 0.15, 0.24, 0.40];
const currentLabels = ['0.09', '0.12', '0.15', '0.24', '0.40'];
const candidateHtml = [
  '<i>j</i><sub>h1</sub>',
  '<i>j</i><sub>n1</sub>',
  '<i>j</i><sub>h2</sub>',
  '<i>j</i><sub>n2</sub>',
  '<i>j</i><sub>p</sub>',
];
const candidateColors = [HARD, NEGATIVE, HARD, NEGATIVE, POSITIVE];

line('b-current-baseline', X(776), currentBaseline, X(1185), currentBaseline, 'strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;');
for (let index = 0; index < currentValues.length; index += 1) {
  const cx = X(barCenters[index]);
  const value = currentValues[index];
  const height = S(225 * value);
  bar(`b-current-${index}`, cx, currentBaseline, S(36), value, S(225), candidateColors[index]);
  text(
    `b-current-value-${index}`,
    currentLabels[index],
    cx - S(31),
    currentBaseline - height - S(31),
    S(62),
    S(28),
    { size: 14 },
  );
  text(
    `b-current-candidate-${index}`,
    candidateHtml[index],
    cx - S(34),
    currentBaseline + S(8),
    S(68),
    S(30),
    { size: 15, color: candidateColors[index], bold: index === 0 || index === 2 },
  );
}

box('b-core-formula-box', X(766), Y(302), S(339), S(145), {
  stroke: FORMULA,
  strokeWidth: 1.6,
});
text(
  'b-core-formulas',
  '<i>R</i><sub>i</sub> = <i>p</i><sub>n1</sub> + <i>p</i><sub>n2</sub><br><i>R</i><sub>i</sub> ≈ 0.36<br><i>d</i><sub>ij</sub> = [max(0, <i>m</i> − <i>s</i><sub>ij</sub>)]<sup>2</sup><br><i>α</i><sub>ij</sub> = <i>d</i><sub>ij</sub> / (Σ<sub>r∈P(i)</sub> <i>d</i><sub>ir</sub> + <i>ε</i>)',
  X(780),
  Y(309),
  S(311),
  S(128),
  { size: 15 },
);

box('b-alpha-box', X(742), Y(459), S(423), S(72), {
  stroke: FORMULA,
  strokeWidth: 1.6,
});
text(
  'b-alpha-values',
  '<i>α</i><sub>h1</sub> ≈ 0.90,&nbsp;&nbsp;&nbsp;&nbsp; <i>α</i><sub>h2</sub> ≈ 0.10<br><span style="font-size:13px">More negative mass goes to the harder positive.</span>',
  X(753),
  Y(465),
  S(400),
  S(59),
  { size: 15 },
);

text('b-delta-h1', 'Δ<i>q</i><sub>h1</sub> ≈ 0.32', X(728), Y(540), S(165), S(34), {
  size: 15,
  color: HARD,
});
text('b-delta-h2', 'Δ<i>q</i><sub>h2</sub> ≈ 0.04', X(974), Y(540), S(165), S(34), {
  size: 15,
  color: HARD,
});
arrow('b-delta-h1-arrow', X(900), Y(531), X(819), Y(588), { color: HARD, width: 4 });
arrow('b-delta-h2-arrow', X(923), Y(531), X(984), Y(588), { color: HARD, width: 1.6 });

text('b-target-label', 'Target {<i>q</i><sub>ij</sub>}', X(668), Y(590), S(130), S(35), {
  size: 15,
  bold: true,
  align: 'left',
});
const targetBaseline = Y(664);
const targetValues = [0.41, 0, 0.18, 0, 0.40];
const targetLabels = ['0.41', '0', '0.18', '0', '0.40'];

line('b-target-baseline', X(776), targetBaseline, X(1185), targetBaseline, 'strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;');
for (let index = 0; index < targetValues.length; index += 1) {
  const cx = X(barCenters[index]);
  const value = targetValues[index];
  const height = value > 0 ? S(166 * value) : 0;
  if (value > 0) {
    bar(`b-target-${index}`, cx, targetBaseline, S(36), value, S(166), candidateColors[index]);
  } else {
    line(
      `b-target-zero-${index}`,
      cx - S(17),
      targetBaseline,
      cx + S(17),
      targetBaseline,
      'strokeColor=#111111;strokeWidth=1.2;endArrow=none;html=1;',
    );
  }
  text(
    `b-target-value-${index}`,
    targetLabels[index],
    cx - S(31),
    targetBaseline - height - S(30),
    S(62),
    S(28),
    { size: 14 },
  );
  text(
    `b-target-candidate-${index}`,
    candidateHtml[index],
    cx - S(34),
    targetBaseline + S(8),
    S(68),
    S(30),
    { size: 15, color: candidateColors[index], bold: index === 0 || index === 2 },
  );
}

box('b-target-formula-box', X(682), Y(705), S(486), S(79), {
  stroke: FORMULA,
  strokeWidth: 1.6,
});
text(
  'b-target-formula',
  '<i>q</i><sub>ij</sub> = stopgrad(<i>p</i><sub>ij</sub> + <i>R</i><sub>i</sub><i>α</i><sub>ij</sub>),&nbsp;&nbsp;&nbsp; <i>j</i> ∈ <i>P</i>(<i>i</i>)<br><i>q</i><sub>ij</sub> = 0,&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; otherwise.',
  X(698),
  Y(713),
  S(452),
  S(61),
  { size: 14 },
);

// ---------------------------------------------------------------------------
// (c) Effect in continuous hash space
// ---------------------------------------------------------------------------

const cube = {
  ftl: [1276, 154],
  ftr: [1565, 154],
  fbr: [1565, 490],
  fbl: [1276, 490],
  btl: [1330, 91],
  btr: [1620, 91],
  bbr: [1620, 424],
  bbl: [1330, 424],
};

function cubeLine(name, from, to, dashed = false) {
  line(
    name,
    X(cube[from][0]),
    Y(cube[from][1]),
    X(cube[to][0]),
    Y(cube[to][1]),
    `strokeColor=${PURPLE};strokeWidth=1.6;dashed=${dashed ? 1 : 0};dashPattern=4 4;endArrow=none;html=1;`,
  );
}

cubeLine('c-front-top', 'ftl', 'ftr');
cubeLine('c-front-right', 'ftr', 'fbr');
cubeLine('c-front-bottom', 'fbl', 'fbr');
cubeLine('c-front-left', 'ftl', 'fbl');
cubeLine('c-back-top', 'btl', 'btr');
cubeLine('c-back-right', 'btr', 'bbr');
cubeLine('c-back-left', 'btl', 'bbl', true);
cubeLine('c-back-bottom', 'bbl', 'bbr', true);
cubeLine('c-depth-tl', 'ftl', 'btl');
cubeLine('c-depth-tr', 'ftr', 'btr');
cubeLine('c-depth-br', 'fbr', 'bbr');
cubeLine('c-depth-bl', 'fbl', 'bbl', true);

for (const [key, [vx, vy]] of Object.entries(cube)) {
  circle(`c-vertex-${key}`, X(vx), Y(vy), S(12), PURPLE, PURPLE, 1);
}

const cAnchor = [1294, 335];
const cPositive = [1319, 360];
const cHard2 = [1447, 314];
const cHard1 = [1535, 164];
const cNeg1 = [1551, 239];
const cNeg2 = [1419, 414];

arrow('c-hard1-pull', X(cHard1[0] - 6), Y(cHard1[1] + 10), X(cAnchor[0] + 10), Y(cAnchor[1] - 10), {
  color: HARD,
  width: 5.5,
});
arrow('c-hard2-pull', X(cHard2[0] - 9), Y(cHard2[1] + 5), X(cAnchor[0] + 15), Y(cAnchor[1] - 3), {
  color: HARD,
  width: 1.7,
});
arrow('c-neg1-push', X(cNeg1[0] + 7), Y(cNeg1[1] - 5), X(1620), Y(199), {
  color: '#555555',
  width: 2,
});
arrow('c-neg2-push', X(cNeg2[0] + 8), Y(cNeg2[1] + 4), X(1521), Y(463), {
  color: '#555555',
  width: 3.3,
});
line(
  'c-positive-link',
  X(cAnchor[0] + 10),
  Y(cAnchor[1] + 6),
  X(cPositive[0] - 7),
  Y(cPositive[1] - 7),
  `strokeColor=${POSITIVE};strokeWidth=1.3;dashed=1;dashPattern=3 3;endArrow=none;html=1;`,
);

circle('c-anchor', X(cAnchor[0]), Y(cAnchor[1]), S(27), ANCHOR, ANCHOR, 1.2);
circle('c-positive', X(cPositive[0]), Y(cPositive[1]), S(21), POSITIVE, '#111111', 1.2);
bullseye('c-hard2', X(cHard2[0]), Y(cHard2[1]), S(31));
bullseye('c-hard1', X(cHard1[0]), Y(cHard1[1]), S(31));
circle('c-neg1', X(cNeg1[0]), Y(cNeg1[1]), S(22), NEGATIVE, '#111111', 1.2);
circle('c-neg2', X(cNeg2[0]), Y(cNeg2[1]), S(22), NEGATIVE, '#111111', 1.2);

text('c-anchor-label', '<i>i</i>', X(1252), Y(315), S(42), S(40), {
  size: 18,
  color: ANCHOR,
  bold: true,
});
text('c-positive-label', '<i>j</i><sub>p</sub>', X(1320), Y(355), S(54), S(38), {
  size: 17,
});
text('c-hard2-label', '<i>j</i><sub>h2</sub>', X(1420), Y(267), S(64), S(38), {
  size: 17,
});
text('c-hard1-label', '<i>j</i><sub>h1</sub>', X(1500), Y(109), S(68), S(40), {
  size: 17,
});
text('c-neg1-label', '<i>j</i><sub>n1</sub>', X(1554), Y(239), S(64), S(38), {
  size: 17,
});
text('c-neg2-label', '<i>j</i><sub>n2</sub>', X(1392), Y(373), S(64), S(38), {
  size: 17,
});

text('c-preserve', 'Preserve<br>well-aligned<br>positives', X(1641), Y(191), S(130), S(102), {
  size: 17,
  color: POSITIVE,
  bold: true,
  align: 'left',
});
text('c-repel', 'Repel negative<br>candidates', X(1641), Y(320), S(135), S(72), {
  size: 17,
  color: NEGATIVE,
  align: 'left',
});
text('c-pull', 'Strongly pull<br>hard positives<br>closer', X(1641), Y(402), S(140), S(100), {
  size: 17,
  color: HARD,
  bold: true,
  align: 'left',
});

box('c-loss-box', X(1261), Y(540), S(480), S(139), {
  stroke: FORMULA,
  strokeWidth: 1.6,
});
text(
  'c-loss-formula',
  '<i>L</i><sub>hp</sub>(<b>H</b>, <b>C</b>) = − 1/|<i>V</i>| Σ<sub>i∈V</sub> Σ<sub>j≠i</sub> <i>q</i><sub>ij</sub> ln <i>p</i><sub>ij</sub><br><br><i>V</i> = { <i>i</i> | <i>P</i>(<i>i</i>) ≠ ∅ }',
  X(1274),
  Y(553),
  S(454),
  S(112),
  { size: 17 },
);
text(
  'c-explanation',
  'Negative candidates have zero target weight but remain in the softmax denominator,<br>compete with positive candidates, and receive repulsive gradients.',
  X(1248),
  Y(695),
  S(515),
  S(74),
  { size: 12, bold: true },
);

// ---------------------------------------------------------------------------
// Shared legend
// ---------------------------------------------------------------------------

box('legend-box', X(499), Y(814), S(824), S(59), {
  stroke: BLUE,
  strokeWidth: 1.6,
});
const legendY = Y(843);
circle('legend-anchor', X(557), legendY, S(28), ANCHOR, ANCHOR, 1.2);
text('legend-anchor-label', 'Anchor', X(580), Y(821), S(105), S(45), {
  size: 16,
  bold: true,
});
circle('legend-positive', X(742), legendY, S(24), POSITIVE, '#111111', 1.2);
text('legend-positive-label', 'Positive', X(764), Y(821), S(115), S(45), {
  size: 16,
  bold: true,
});
bullseye('legend-hard', X(928), legendY, S(31));
text('legend-hard-label', 'Hard positive', X(951), Y(821), S(145), S(45), {
  size: 16,
  bold: true,
});
circle('legend-negative', X(1160), legendY, S(24), NEGATIVE, '#111111', 1.2);
text('legend-negative-label', 'Negative', X(1183), Y(821), S(112), S(45), {
  size: 16,
  bold: true,
});

xml = xml.replace(
  /([ \t]*<\/root>)/,
  `${cells.join(newline)}${newline}$1`,
);

const tempPath = `${diagramPath}.loss-layers-${process.pid}.tmp`;
await writeFile(tempPath, xml, 'utf8');
try {
  await rename(tempPath, diagramPath);
} catch (error) {
  // The live bridge may briefly hold the file on Windows.
  if (error?.code !== 'EPERM' && error?.code !== 'EEXIST') throw error;
  await writeFile(diagramPath, xml, 'utf8');
  await rm(tempPath, { force: true });
}

console.log(`DIAGRAM_UPDATED=${diagramPath}`);
console.log(`LOSS_REFERENCE_EMBEDDED=${referencePath}`);
console.log(`LOSS_EDITABLE_OBJECTS=${sequence}`);
