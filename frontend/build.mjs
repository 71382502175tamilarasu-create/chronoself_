import fs from "node:fs";
import path from "node:path";
import * as esbuild from "esbuild-wasm";

const outDir = path.resolve("dist");
const assetsDir = path.join(outDir, "assets");
fs.mkdirSync(assetsDir, { recursive: true });

const buildApiBase = JSON.stringify(
  process.env.VITE_API_BASE || process.env.CHRONOSELF_API_BASE || ""
);

await esbuild.build({
  entryPoints: ["src/main.jsx"],
  bundle: true,
  format: "esm",
  loader: { ".js": "jsx", ".jsx": "jsx" },
  external: ["./login-bg.jpg"],
  outdir: assetsDir,
  entryNames: "main",
  define: {
    "process.env.NODE_ENV": '"production"',
    "process.env.CHRONOSELF_API_BASE": buildApiBase,
  },
});

const loginBgSrc = path.resolve("src", "assets", "login-bg.jpg");
if (fs.existsSync(loginBgSrc)) {
  fs.copyFileSync(loginBgSrc, path.join(assetsDir, "login-bg.jpg"));
}

const faviconSvg = encodeURIComponent(
  '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0%" stop-color="#0284c7"/><stop offset="100%" stop-color="#38bdf8"/></linearGradient></defs><rect width="32" height="32" rx="8" fill="url(#g)"/><path d="M16 5a5 5 0 0 0-5 5v1H9a4 4 0 0 0-4 4v3a4 4 0 0 0 4 4h1v3l4-3h5a4 4 0 0 0 4-4v-3a4 4 0 0 0-4-4h-1v-1a5 5 0 0 0-5-5z" fill="none" stroke="#fff" stroke-width="2"/><circle cx="13" cy="16" r="1.5" fill="#fff"/><circle cx="19" cy="16" r="1.5" fill="#fff"/></svg>'
);

const html = `<!doctype html>
<html lang="en">
  <head>
    <meta charset="UTF-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1.0" />
    <title>ChronoSelf — Self-Aware Temporal Behaviour AI</title>
    <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,${faviconSvg}" />
    <link rel="stylesheet" href="./assets/main.css" />
  </head>
  <body>
    <div id="root"></div>
    <script type="module" src="./assets/main.js"></script>
  </body>
</html>
`;

fs.writeFileSync(path.join(outDir, "index.html"), html, "utf-8");
console.log("Built ChronoSelf React frontend cleanly into dist/");
