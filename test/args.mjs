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

/** Band from id prefix: `l3-spine` → `L3`. */
export function bandFromId(fixtureOrId) {
  const id = typeof fixtureOrId === 'string'
    ? fixtureOrId
    : String(fixtureOrId?.id || '');
  const m = /^l(\d+)\b/i.exec(id);
  return m ? `L${Number(m[1])}` : '';
}

/**
 * Match --only tokens: exact fixture id, or band shorthand (`l1` / `L1` → band L1).
 */
export function fixtureMatchesOnly(fixture, tokens) {
  if (!tokens || !tokens.length) return true;
  const id = String(fixture.id || '');
  const band = bandFromId(fixture);
  for (const raw of tokens) {
    const t = String(raw).trim();
    if (!t) continue;
    if (id === t) return true;
    const m = /^l0*(\d+)$/i.exec(t);
    if (m && band === `L${Number(m[1])}`) return true;
  }
  return false;
}

/** Filter fixtures by --only= (ids and/or bands). */
export function filterFixtures(fixtures, onlyRaw) {
  const tokens = Array.isArray(onlyRaw) ? onlyRaw : onlyIds(onlyRaw);
  if (!tokens || !tokens.length) return fixtures;
  return fixtures.filter((f) => fixtureMatchesOnly(f, tokens));
}
