// 把 template.html 编译成 index.html：内联图标 + 火花线
import fs from "node:fs";
import path from "node:path";

const ROOT = path.dirname(decodeURIComponent(new URL(import.meta.url).pathname.replace(/^\/([A-Za-z]:)/, "$1")));
const ICONS = path.join(ROOT, "..", "icons");

const EXTRA = {
  search:
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="7"/><path d="m20 20-3.6-3.6"/></svg>',
  "triangle-alert":
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
  "flask-conical":
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2v6a2 2 0 0 0 .245.96l5.51 10.08A2 2 0 0 1 18 22H6a2 2 0 0 1-1.755-2.96l5.51-10.08A2 2 0 0 0 10 8V2"/><path d="M6.453 15h11.094"/><path d="M8.5 2h7"/></svg>',
  "chevron-down":
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"><path d="m6 9 6 6 6-6"/></svg>',
};

function icon(name, size = 18) {
  let raw = EXTRA[name];
  if (!raw) {
    const file = path.join(ICONS, name + ".svg");
    if (!fs.existsSync(file)) throw new Error("missing icon: " + name);
    raw = fs.readFileSync(file, "utf8");
  }
  let body = raw.replace(/^[\s\S]*?<svg[^>]*>/, "").replace(/<\/svg>\s*$/, "");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="${size}" height="${size}" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${body}</svg>`;
}

const SPARKS = [
  "M0 20 L8 18 L16 19 L24 15 L32 16 L40 13 L48 14 L56 11 L64 12 L72 9 L84 7",
  "M0 15 L8 16 L16 12 L24 13 L32 9 L40 11 L48 8 L56 9 L64 6 L72 7 L84 5",
  "M0 6 L8 7 L16 6 L24 9 L32 8 L40 12 L48 11 L56 16 L64 15 L72 20 L84 22",
  "M0 18 L12 18 L24 17 L36 18 L48 16 L60 17 L72 16 L84 17",
  "M0 12 L8 14 L16 11 L24 13 L32 10 L40 12 L48 9 L56 11 L64 8 L72 10 L84 8",
];

let html = fs.readFileSync(path.join(ROOT, "template.html"), "utf8");
html = html.replace(/\{\{icon:([a-z0-9-]+)(?:\s+(\d+))?\}\}/g, (_, n, s) => icon(n, s ? Number(s) : 18));
html = html.replace(/\{\{spark:(\d+)\}\}/g, (_, i) => `<polyline points="${SPARKS[Number(i)]}" />`);

fs.writeFileSync(path.join(ROOT, "index.html"), html);
console.log("built index.html", html.length, "bytes");
