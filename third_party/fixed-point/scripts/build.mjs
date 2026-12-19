/**
 * Zero-dependency TypeScript -> ESM build script for third_party/fixed-point.
 * Strips TS type annotations from src/fixed-point.ts to emit dist/fixed-point.esm.js.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const srcPath = path.join(root, 'src', 'fixed-point.ts');
const distDir = path.join(root, 'dist');
const outPath = path.join(distDir, 'fixed-point.esm.js');

let code = fs.readFileSync(srcPath, 'utf8');

// 1. Remove `type ... = ...;` aliases and `export interface ... { ... }` blocks.
code = code.replace(/^type\s+\w+\s*=\s*[^;]+;\n/gm, '');
code = code.replace(/^export\s+interface\s+\w+\s*\{[\s\S]*?\n\}\n/gm, '');

// 2. Remove class field declarations (`  bn: bigint;`, `  bits: int;`, `  sig: int;`) and `static readonly` modifiers.
code = code.replace(/^\s+(?:bn|bits|sig):\s*(?:bigint|int|number);\n/gm, '');
code = code.replace(/\bstatic\s+readonly\s+/g, 'static ');

// 3. Strip `: Type` annotations on typed variables (`const x: float =`, `let n: int =`, `const m = new Map<...>(...)`).
code = code.replace(/new\s+Map<[^>\n]+>\(/g, 'new Map(');
code = code.replace(
  /\b(const|let)\s+(\w+):\s*(?:readonly\s+(?:float|int|bigint)\[\]|(?:float|int|bigint|string|boolean)(?:\[\])?(?:\s*\|\s*(?:undefined|null|bigint|number))?)\s*=/g,
  '$1 $2 =',
);
code = code.replace(/\blet\s+(\w+):\s*(?:float|int|bigint|string|boolean);/g, 'let $1;');

// 4. Strip function/method parameter types and return types.
const stripParamTypes = (params) => {
  const parts = [];
  let depth = 0;
  let cur = '';
  for (let i = 0; i < params.length; i++) {
    const ch = params[i];
    if (ch === '(' || ch === '{' || ch === '<' || ch === '[') depth++;
    else if (ch === ')' || ch === '}' || ch === ']' || (ch === '>' && params[i - 1] !== '=')) depth--;
    if (ch === ',' && depth === 0) {
      parts.push(cur);
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (cur.trim()) parts.push(cur);
  return parts.map((p) => {
    const trimmed = p.trim();
    let d = 0;
    let eqIdx = -1;
    let colonIdx = -1;
    for (let i = 0; i < trimmed.length; i++) {
      const ch = trimmed[i];
      if (ch === '(' || ch === '{' || ch === '<' || ch === '[') d++;
      else if (ch === ')' || ch === '}' || ch === '>' || ch === ']') d--;
      else if (d === 0) {
        if (ch === ':' && colonIdx < 0) colonIdx = i;
        else if (ch === '=' && trimmed[i + 1] !== '>' && eqIdx < 0) eqIdx = i;
      }
    }
    if (colonIdx < 0) return trimmed.replace(/\?$/, '');
    const name = trimmed.slice(0, colonIdx).trim().replace(/\?$/, '');
    if (eqIdx > colonIdx) {
      const defVal = trimmed.slice(eqIdx + 1).trim();
      return `${name} = ${defVal}`;
    }
    return name;
  }).join(', ');
};

code = code.replace(
  /^(\s*(?:export\s+)?(?:static\s+)?(?:get\s+)?(?:function\s+)?\w+)\(([^)\n]*(?:\([^)]*\)[^)\n]*)*)\)(?:\s*:\s*(?:\{[^}]+\}(?:\s*\|\s*\w+)?|[^{}\n]+))?\s*\{/gm,
  (_m, head, params) => `${head}(${stripParamTypes(params)}) {`,
);

// Inline arrow functions `(e10: int): bigint =>`
code = code.replace(
  /\(([^()\n]+:\s*[^()\n]+)\)(?:\s*:\s*[\w|<>[\]\s]+)?\s*=>/g,
  (_m, params) => `(${stripParamTypes(params)}) =>`,
);

fs.mkdirSync(distDir, { recursive: true });
fs.writeFileSync(outPath, code, 'utf8');
console.log(`built ${path.relative(root, outPath)} (${code.length} bytes)`);
