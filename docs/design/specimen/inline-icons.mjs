// 把 图标/ 目录下的 SVG 内联进样张页面（构建期一次性，页面不依赖网络与 fetch）
import fs from "node:fs";
import path from "node:path";

const DIR = path.resolve("D:/Vibe Coding/jszx-/docs/design/icons");
const PAGES = [
  "D:/Vibe Coding/jszx-/docs/design/specimen/index.html",
  "D:/Vibe Coding/jszx-/docs/design/specimen/motion.html",
];

const cache = new Map();

function svgFor(name, size) {
  if (!cache.has(name)) {
    const file = path.join(DIR, `${name}.svg`);
    if (!fs.existsSync(file)) throw new Error(`missing icon: ${name}`);
    cache.set(name, fs.readFileSync(file, "utf8"));
  }
  let svg = cache.get(name);
  svg = svg
    .replace(/\sclass="[^"]*"/, "")
    .replace(/width="24"/, `width="${size}"`)
    .replace(/height="24"/, `height="${size}"`)
    .replace(/stroke-width="2"/, 'stroke-width="1.6"');
  return svg;
}

let total = 0;
for (const page of PAGES) {
  let html = fs.readFileSync(page, "utf8");
  html = html.replace(
    /<span class="ic" data-icon="([a-z0-9-]+)"(?: data-size="(\d+)")?><\/span>/g,
    (_, name, size) => {
      total += 1;
      return `<span class="ic">${svgFor(name, size || 20)}</span>`;
    },
  );
  fs.writeFileSync(page, html);
}

console.log(`inlined ${total} icons`);
