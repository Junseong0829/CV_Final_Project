import fs from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const workspace = path.resolve(path.dirname(__filename), '..');
const nodeModules = 'C:/Users/USER/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const markedRoot = path.join(nodeModules, '.pnpm/marked@17.0.5/node_modules/marked');
const playwrightRoot = path.join(nodeModules, '.pnpm/playwright@1.60.0/node_modules/playwright');

const { marked } = await import(pathToFileURL(path.join(markedRoot, 'lib/marked.esm.js')).href);
const { chromium } = await import(pathToFileURL(path.join(playwrightRoot, 'index.mjs')).href);

const mdPath = path.join(workspace, 'PROJECT_REPORT_KR.md');
const outDir = path.join(workspace, 'outputs', 'report');
const htmlPath = path.join(outDir, 'PROJECT_REPORT_KR.html');
const pdfPath = path.join(workspace, 'PROJECT_REPORT_KR.pdf');
const chromeCandidates = [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  'C:/Program Files (x86)/Google/Chrome/Application/chrome.exe',
  'C:/Program Files/Microsoft/Edge/Application/msedge.exe',
  'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe',
];

function toFileUrl(inputPath) {
  const normalized = inputPath.replace(/\\/g, '/');
  return pathToFileURL(normalized).href;
}

let markdown = await fs.readFile(mdPath, 'utf8');
markdown = markdown.replace(/!\[([^\]]*)\]\(<([^>]+)>\)/g, (_match, alt, imagePath) => {
  const src = /^[a-z]+:/i.test(imagePath) && !/^[A-Za-z]:/.test(imagePath)
    ? imagePath
    : toFileUrl(imagePath);
  return `![${alt}](${src})`;
});

marked.setOptions({ gfm: true, breaks: false });

const css = `
@page { size: A4; margin: 18mm 16mm 19mm; }
* { box-sizing: border-box; }
body {
  margin: 0;
  color: #202124;
  background: #fff;
  font-family: "Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", Arial, sans-serif;
  font-size: 10.4pt;
  line-height: 1.72;
  word-break: keep-all;
  overflow-wrap: anywhere;
}
main { width: 100%; }
h1, h2, h3, h4 {
  color: #111827;
  line-height: 1.34;
  page-break-after: avoid;
  break-after: avoid;
}
h1 {
  font-size: 23pt;
  margin: 0 0 15mm;
  padding-bottom: 6mm;
  border-bottom: 2px solid #111827;
  letter-spacing: 0;
}
h2 {
  font-size: 15.5pt;
  margin: 11mm 0 3.5mm;
  padding-bottom: 1.7mm;
  border-bottom: 1px solid #d7dde6;
}
h3 { font-size: 12.4pt; margin: 7mm 0 2.4mm; }
h4 { font-size: 11pt; margin: 5mm 0 2mm; }
p { margin: 0 0 3.2mm; }
blockquote {
  margin: 4mm 0;
  padding: 2.8mm 4mm;
  border-left: 3px solid #2563eb;
  background: #f5f8ff;
  color: #1f2937;
}
blockquote p { margin: 0; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 4.8mm 0 6mm;
  font-size: 9.2pt;
  page-break-inside: avoid;
  break-inside: avoid;
}
th, td {
  border: 1px solid #d7dde6;
  padding: 2mm 2.3mm;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  color: #111827;
  font-weight: 700;
}
td[align="right"], th[align="right"] { text-align: right; }
code {
  font-family: Consolas, "Cascadia Mono", "Courier New", monospace;
  font-size: 9pt;
  background: #f3f4f6;
  border-radius: 3px;
  padding: 0.2mm 0.8mm;
}
pre {
  margin: 4mm 0 5mm;
  padding: 3.2mm 3.6mm;
  background: #0f172a;
  color: #e5e7eb;
  border-radius: 5px;
  overflow: hidden;
  white-space: pre-wrap;
  page-break-inside: avoid;
  break-inside: avoid;
}
pre code {
  background: transparent;
  color: inherit;
  padding: 0;
  font-size: 8.8pt;
}
img {
  display: block;
  max-width: 100%;
  max-height: 170mm;
  height: auto;
  margin: 4mm auto 7mm;
  border: 1px solid #d7dde6;
}
ul, ol {
  margin: 0 0 4mm 6mm;
  padding-left: 5mm;
}
li { margin: 0 0 1.5mm; }
a { color: #1d4ed8; text-decoration: none; }
hr {
  border: 0;
  border-top: 1px solid #d7dde6;
  margin: 8mm 0;
}
`;

const html = `<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Interpretable Image Classification 보고서</title>
<style>${css}</style>
</head>
<body><main>${marked.parse(markdown)}</main></body>
</html>`;

await fs.mkdir(outDir, { recursive: true });
await fs.writeFile(htmlPath, html, 'utf8');

let executablePath;
for (const candidate of chromeCandidates) {
  try {
    await fs.access(candidate);
    executablePath = candidate;
    break;
  } catch {
    // Try the next installed browser candidate.
  }
}

const browser = await chromium.launch({
  headless: true,
  ...(executablePath ? { executablePath } : {}),
});
const page = await browser.newPage({
  viewport: { width: 1240, height: 1754 },
  deviceScaleFactor: 1,
});

await page.goto(toFileUrl(htmlPath), { waitUntil: 'networkidle' });
await page.emulateMedia({ media: 'print' });
await page.pdf({
  path: pdfPath,
  format: 'A4',
  printBackground: true,
  preferCSSPageSize: true,
  displayHeaderFooter: true,
  headerTemplate: '<div></div>',
  footerTemplate: '<div style="width:100%;font-size:8px;color:#6b7280;text-align:center;padding:0 16mm;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  margin: { top: '18mm', right: '16mm', bottom: '19mm', left: '16mm' },
});

await browser.close();

const stat = await fs.stat(pdfPath);
console.log(JSON.stringify({
  pdfPath,
  htmlPath,
  bytes: stat.size,
}, null, 2));
