/** Shared CLI flags for test scripts: --name=value or --name. */
export function arg(name, fallback = null) {
  const pref = `--${name}=`;
  const hit = process.argv.find((a) => a.startsWith(pref));
  if (hit) return hit.slice(pref.length);
  if (process.argv.includes(`--${name}`)) return true;
  return fallback;
}

export function onlyIds(raw) {
  return raw
    ? String(raw).split(',').map((s) => s.trim()).filter(Boolean)
    : null;
}
