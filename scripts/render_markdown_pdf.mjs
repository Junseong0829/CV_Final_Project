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

const args = process.argv.slice(2);
function readArg(name, fallback) {
  const index = args.indexOf(name);
  if (index === -1 || index + 1 >= args.length) {
    return fallback;
  }
  return args[index + 1];
}

const mdPath = path.resolve(workspace, readArg('--input', 'reports/team_meeting_part_object_report.md'));
const pdfPath = path.resolve(workspace, readArg('--output', 'reports/team_meeting_part_object_report.pdf'));
const htmlPath = pdfPath.replace(/\.pdf$/i, '.html');
const title = readArg('--title', 'Part-Object CBM 개선 보고서');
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

function resolveImagePath(imagePath) {
  if (/^[a-z]+:/i.test(imagePath) && !/^[A-Za-z]:/.test(imagePath)) {
    return imagePath;
  }
  const cleaned = imagePath.replace(/^file:\/\//i, '');
  const resolved = /^[A-Za-z]:[\\/]/.test(cleaned)
    ? cleaned
    : path.resolve(path.dirname(mdPath), cleaned);
  return toFileUrl(resolved);
}

let markdown = await fs.readFile(mdPath, 'utf8');
markdown = markdown.replace(/!\[([^\]]*)\]\(<([^>]+)>\)/g, (_match, alt, imagePath) => {
  return `![${alt}](${resolveImagePath(imagePath)})`;
});
markdown = markdown.replace(/!\[([^\]]*)\]\(([^)]+)\)/g, (_match, alt, imagePath) => {
  return `![${alt}](${resolveImagePath(imagePath)})`;
});

marked.setOptions({ gfm: true, breaks: false });

const css = `
@page { size: A4; margin: 17mm 15mm 18mm; }
* { box-sizing: border-box; }
body {
  margin: 0;
  color: #202124;
  background: #fff;
  font-family: "Malgun Gothic", "Noto Sans KR", Arial, sans-serif;
  font-size: 10.2pt;
  line-height: 1.66;
  word-break: keep-all;
  overflow-wrap: anywhere;
}
main { width: 100%; }
h1, h2, h3 {
  color: #111827;
  line-height: 1.34;
  break-after: avoid;
}
h1 {
  font-size: 23pt;
  margin: 0 0 12mm;
  padding-bottom: 5mm;
  border-bottom: 2px solid #111827;
}
h2 {
  font-size: 15pt;
  margin: 9mm 0 3mm;
  padding-bottom: 1.6mm;
  border-bottom: 1px solid #d7dde6;
}
h3 { font-size: 12pt; margin: 6mm 0 2mm; }
p { margin: 0 0 3mm; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 4.5mm 0 5.5mm;
  font-size: 8.8pt;
  break-inside: avoid;
}
th, td {
  border: 1px solid #d7dde6;
  padding: 1.8mm 2.1mm;
  vertical-align: top;
}
th {
  background: #f1f5f9;
  color: #111827;
  font-weight: 700;
}
code {
  font-family: Consolas, "Cascadia Mono", "Courier New", monospace;
  font-size: 8.8pt;
  background: #f3f4f6;
  border-radius: 3px;
  padding: 0.2mm 0.8mm;
}
pre {
  margin: 3.5mm 0 4.5mm;
  padding: 3mm 3.4mm;
  background: #0f172a;
  color: #e5e7eb;
  border-radius: 5px;
  white-space: pre-wrap;
  break-inside: avoid;
}
pre code {
  background: transparent;
  color: inherit;
  padding: 0;
  font-size: 8.6pt;
}
img {
  display: block;
  max-width: 100%;
  max-height: 112mm;
  height: auto;
  margin: 3.8mm auto 6mm;
  border: 1px solid #d7dde6;
}
ul, ol {
  margin: 0 0 3.5mm 6mm;
  padding-left: 5mm;
}
li { margin: 0 0 1.2mm; }
a { color: #1d4ed8; text-decoration: none; }
`;

const html = `<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>${title}</title>
<style>${css}</style>
</head>
<body><main>${marked.parse(markdown)}</main></body>
</html>`;

await fs.mkdir(path.dirname(pdfPath), { recursive: true });
await fs.writeFile(htmlPath, html, 'utf8');

let executablePath;
for (const candidate of chromeCandidates) {
  try {
    await fs.access(candidate);
    executablePath = candidate;
    break;
  } catch {
    // Try the next browser candidate.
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
  footerTemplate: '<div style="width:100%;font-size:8px;color:#6b7280;text-align:center;padding:0 15mm;"><span class="pageNumber"></span> / <span class="totalPages"></span></div>',
  margin: { top: '17mm', right: '15mm', bottom: '18mm', left: '15mm' },
});

await browser.close();

const stat = await fs.stat(pdfPath);
console.log(JSON.stringify({ pdfPath, htmlPath, bytes: stat.size }, null, 2));
