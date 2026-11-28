// 从 lucide-react 抽取图标路径，生成静态 SVG 片段（构建一次产物，不参与运行时）
import fs from "node:fs";
import path from "node:path";

const ROOT = "D:/Vibe Coding/_probe_shadcn/app/node_modules/lucide-react/dist/esm/icons";
const OUT = "D:/Vibe Coding/jszx-/docs/design/specimen/index.html";

const names = [
  "layout-dashboard",
  "route",
  "triangle-alert",
  "sliders-horizontal",
  "flask-conical",
  "activity",
  "cctv",
  "gauge",
  "timer",
  "radio",
  "sun",
  "moon",
  "search",
  "download",
  "folder-open",
  "play",
  "filter",
  "chevron-down",
];

function readData(name, depth = 0) {
  const src = fs.readFileSync(path.join(ROOT, `${name}.mjs`), "utf8");
  if (depth > 5) throw new Error("alias loop " + name);
  if (!src.includes("__iconData")) {
    const m = src.match(/from\s+['"]\.\/([a-z0-9-]+)\.mjs['"]/);
    if (!m) throw new Error("no iconData " + name);
    return readData(m[1], depth + 1);
  }
  const start = src.indexOf("{", src.indexOf("const __iconData ="));
  let level = 0, end = start;
  for (let i = start; i < src.length; i++) {
    if (src[i] === "{") level++;
    else if (src[i] === "}") { level--; if (level === 0) { end = i + 1; break; } }
  }
  return new Function(`return (${src.slice(start, end)});`)();
}

function loadIcon(name) {
  const data = readData(name);
  const children = data.node
    .map(([tag, attrs]) => {
      const a = Object.entries(attrs)
        .filter(([k]) => k !== "key")
        .map(([k, v]) => `${k}="${String(v).replace(/"/g, "&quot;")}"`)
        .join(" ");
      return `<${tag} ${a}/>`;
    })
    .join("");
  return `<div class="cell"><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${children}</svg><span>${name}</span></div>`;
}

const cells = names.map(loadIcon).join("\n        ");
const html = fs.readFileSync(OUT, "utf8");
if (html.includes("<!--ICONS-->")) {
  fs.writeFileSync(OUT, html.replace("<!--ICONS-->", cells));
  console.log("injected", names.length, "icons");
}
