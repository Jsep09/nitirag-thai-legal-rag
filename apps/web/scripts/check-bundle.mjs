// Fails the build if the built bundle contains key-like strings or OPENAI references.
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const dist = fileURLToPath(new URL("../dist", import.meta.url));
const patterns = [
  { name: "OpenAI-style key (sk-...)", re: /sk-[A-Za-z0-9_-]{8,}/ },
  { name: "OPENAI substring", re: /OPENAI/i },
];

function* walk(dir) {
  for (const f of readdirSync(dir)) {
    const p = join(dir, f);
    if (statSync(p).isDirectory()) yield* walk(p);
    else yield p;
  }
}

let files;
try {
  files = [...walk(dist)];
} catch {
  console.error(`check-bundle: ${dist} not found; run the build first`);
  process.exit(1);
}

const hits = [];
for (const file of files) {
  if (/\.(png|jpe?g|gif|webp|ico|woff2?|ttf|eot)$/i.test(file)) continue;
  const text = readFileSync(file, "utf8");
  for (const { name, re } of patterns) if (re.test(text)) hits.push(`${file}: ${name}`);
}
if (hits.length) {
  console.error("check-bundle FAILED: possible secret in public bundle:\n" + hits.join("\n"));
  process.exit(1);
}
console.log(`check-bundle: OK (${files.length} files scanned)`);
