import { readFile, rename, rm, writeFile } from 'node:fs/promises';
import { resolve } from 'node:path';

const diagramPath = resolve(process.argv[2]);
if (!diagramPath) {
  throw new Error('Usage: node convert_loss_formulas_to_mathjax.mjs <diagram.drawio>');
}

let xml = await readFile(diagramPath, 'utf8');
if (!xml.includes('<mxGraphModel') || !xml.includes('math="1"')) {
  throw new Error('The Draw.io document must be uncompressed and have MathJax enabled.');
}

// Only the value attributes of formula-bearing cells in Loss — Editable are
// changed. Geometry, style, colors, edges, layers, and every other cell remain
// byte-for-byte untouched.
const formulas = new Map([
  ['transition-b-c-label', String.raw`optimize<br>\(\mathcal{L}_{\mathrm{hp}}\)`],

  ['a-anchor-label', String.raw`Anchor&nbsp; \(i\)`],
  ['a-boundary-title', String.raw`Similarity boundary&nbsp; \(m\)`],
  ['a-boundary-caption', String.raw`illustrated with&nbsp; \(m=0.1\)`],
  ['a-h1-label', String.raw`\(j_{h1}\)`],
  ['a-n1-label', String.raw`\(j_{n1}\)`],
  ['a-h2-label', String.raw`\(j_{h2}\)`],
  ['a-n2-label', String.raw`\(j_{n2}\)`],
  ['a-p-label', String.raw`\(j_{p}\)`],
  ['a-axis-title', String.raw`Candidate cosine similarity to anchor&nbsp; \(i\)`],
  [
    'a-similarity-formula',
    String.raw`\(s_{ij}=\cos\!\left(\mathbf{h}_{i},\mathbf{h}_{j}\right)\)`,
  ],
  [
    'a-positive-set-formula',
    String.raw`\(P(i)=\left\{j\in\{1,\ldots,B\}\setminus\{i\}\mid \mathbf{c}_{i}^{\top}\mathbf{c}_{j}>0\right\}\)`,
  ],

  [
    'b-softmax-formula',
    String.raw`\(p_{ij}=\operatorname{softmax}_{j}\!\left(s_{ij}/\tau\right)\)`,
  ],
  ['b-example-label', String.raw`Illustrative example: \(\tau=0.4\)`],
  ['b-current-label', String.raw`Current \(\{p_{ij}\}\)`],
  ['b-current-candidate-0', String.raw`\(j_{h1}\)`],
  ['b-current-candidate-1', String.raw`\(j_{n1}\)`],
  ['b-current-candidate-2', String.raw`\(j_{h2}\)`],
  ['b-current-candidate-3', String.raw`\(j_{n2}\)`],
  ['b-current-candidate-4', String.raw`\(j_{p}\)`],
  [
    'b-core-formulas',
    String.raw`\(\begin{aligned}
R_i &= p_{n1}+p_{n2},\\
R_i &\approx 0.36,\\
d_{ij} &= \left[\max\!\left(0,m-s_{ij}\right)\right]^2,\\
\alpha_{ij} &= \frac{d_{ij}}{\sum_{r\in P(i)}d_{ir}+\epsilon}.
\end{aligned}\)`,
  ],
  [
    'b-alpha-values',
    String.raw`\(\alpha_{h1}\approx0.90,\qquad\alpha_{h2}\approx0.10\)<br><span style="font-size:13px">More negative mass goes to the harder positive.</span>`,
  ],
  ['b-delta-h1', String.raw`\(\Delta q_{h1}\approx0.32\)`],
  ['b-delta-h2', String.raw`\(\Delta q_{h2}\approx0.04\)`],
  ['b-target-label', String.raw`Target \(\{q_{ij}\}\)`],
  ['b-target-candidate-0', String.raw`\(j_{h1}\)`],
  ['b-target-candidate-1', String.raw`\(j_{n1}\)`],
  ['b-target-candidate-2', String.raw`\(j_{h2}\)`],
  ['b-target-candidate-3', String.raw`\(j_{n2}\)`],
  ['b-target-candidate-4', String.raw`\(j_{p}\)`],
  [
    'b-target-formula',
    String.raw`\(
q_{ij}=\operatorname{stopgrad}\!\left(
\begin{cases}
p_{ij}+R_i\alpha_{ij}, & j\in P(i),\\
0, & \text{otherwise}.
\end{cases}
\right)
\)`,
  ],

  ['c-anchor-label', String.raw`\(i\)`],
  ['c-positive-label', String.raw`\(j_{p}\)`],
  ['c-hard2-label', String.raw`\(j_{h2}\)`],
  ['c-hard1-label', String.raw`\(j_{h1}\)`],
  ['c-neg1-label', String.raw`\(j_{n1}\)`],
  ['c-neg2-label', String.raw`\(j_{n2}\)`],
  [
    'c-loss-formula',
    String.raw`\(
\begin{aligned}
\mathcal{L}_{\mathrm{hp}}(\mathbf{H},\mathbf{C})
&=-\frac{1}{|\mathcal{V}|}
\sum_{i\in\mathcal{V}}\sum_{j\ne i}q_{ij}\ln p_{ij},\\[3pt]
\mathcal{V}&=\left\{i\mid P(i)\ne\varnothing\right\}.
\end{aligned}
\)`,
  ],
]);

const formulaFontSizes = new Map([
  ['a-positive-set-formula', 12],
  ['b-core-formulas', 12],
  ['b-target-formula', 10],
  ['c-loss-formula', 12],
]);

function escapeAttribute(value) {
  return value
    .replaceAll('&', '&amp;')
    .replaceAll('"', '&quot;')
    .replaceAll('<', '&lt;')
    .replaceAll('>', '&gt;')
    .replaceAll('\r', '')
    .replaceAll('\n', '&#xa;');
}

let replacements = 0;
const missing = [];

for (const [suffix, formula] of formulas) {
  const pattern = new RegExp(
    `(<mxCell id="loss-[^"]*-${suffix}"[^>]*\\bvalue=")[^"]*(")`,
  );
  if (!pattern.test(xml)) {
    missing.push(suffix);
    continue;
  }
  xml = xml.replace(pattern, `$1${escapeAttribute(formula)}$2`);
  replacements += 1;
}

if (missing.length > 0) {
  throw new Error(`Formula cells not found: ${missing.join(', ')}`);
}

for (const [suffix, fontSize] of formulaFontSizes) {
  const pattern = new RegExp(
    `(<mxCell id="loss-[^"]*-${suffix}"[^>]*\\bstyle="[^"]*\\bfontSize=)[^;"]+`,
  );
  if (!pattern.test(xml)) {
    throw new Error(`Formula style not found: ${suffix}`);
  }
  xml = xml.replace(pattern, `$1${fontSize}`);
}

const tempPath = `${diagramPath}.mathjax-${process.pid}.tmp`;
await writeFile(tempPath, xml, 'utf8');
try {
  await rename(tempPath, diagramPath);
} catch (error) {
  if (error?.code !== 'EPERM' && error?.code !== 'EEXIST') throw error;
  await writeFile(diagramPath, xml, 'utf8');
  await rm(tempPath, { force: true });
}

console.log(`FORMULAS_CONVERTED=${replacements}`);
console.log(`DIAGRAM_UPDATED=${diagramPath}`);
