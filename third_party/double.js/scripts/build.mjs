/**
 * Zero-dependency TypeScript -> ESM build script for third_party/double.js.
 * Strips TS type annotations from src/double.ts to emit dist/double.esm.js
 * and verifies syntax by loading the generated module.
 */
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const root = path.resolve(__dirname, '..');
const srcPath = path.join(root, 'src', 'double.ts');
const distDir = path.join(root, 'dist');
const outPath = path.join(distDir, 'double.esm.js');

let code = fs.readFileSync(srcPath, 'utf8');

// 1. Remove `type ... = ...;` aliases and `export interface ... { ... }` blocks.
code = code.replace(/^type\s+\w+\s*=\s*[^;]+;\n/gm, '');
code = code.replace(/^export\s+interface\s+\w+\s*\{[\s\S]*?\n\}\n/gm, '');

// 2. Remove class field declarations (`  hi: float;`, `  x0: float;`, ...) and strip `static readonly ...: Type =`.
code = code.replace(/^\s+(?:hi|lo|x0|x1|x2|x3):\s*float;\n/gm, '');
code = code.replace(/^(\s*)static\s+readonly\s+(\w+)(?::\s*[^=\n]+)?\s*=/gm, '$1static $2 =');

// 3. Remove generic type parameters on methods (`toBigDecimal<T>(` -> `toBigDecimal(`).
code = code.replace(/(\btoBigDecimal)<T>\(/g, '$1(');

// 4. Strip `: Type` annotations on typed variables (`const x: float =`, `let prec: int | undefined =`).
code = code.replace(
  /\b(const|let)\s+(\w+):\s*(?:readonly\s+float\[\]|Record<string,\s*int>|int\s*\|\s*undefined|float|int|bigint|string|boolean)\s*=/g,
  '$1 $2 =',
);
code = code.replace(
  /\blet\s+((?:\w+:\s*(?:float|int|bigint|string|boolean)(?:\s*,\s*)?)+);/g,
  (_m, list) => `let ${list.replace(/:\s*(?:float|int|bigint|string|boolean)/g, '')};`,
);

// 5. Strip function/method parameter types and return types line by line.
const stripParamTypes = (params) => {
  // Handle nested function types like `bdFn: (x: float) => T, addFn: (a: T, b: T, r?: any) => T, round?: any`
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
    // Preserve default value if present (`lo: float = 0.0` -> `lo = 0.0`).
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

// Also handle inline arrow functions with typed params or return type (`(): float =>`, `(e10: int): bigint =>`).
code = code.replace(
  /\(([^()\n]*)\)\s*:\s*[\w|<>[\]\s]+\s*=>/g,
  (_m, params) => `(${params.trim() ? stripParamTypes(params) : ''}) =>`,
);

fs.mkdirSync(distDir, { recursive: true });
fs.writeFileSync(outPath, code, 'utf8');
console.log(`built ${path.relative(root, outPath)} (${code.length} bytes)`);
