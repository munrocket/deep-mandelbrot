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

/** Same gate as the app's auto-BLA (`shouldAutoBla`). */
const AUTO_BLA_SCALE = 1e-20;

/**
 * Mode the interactive app would run for this fixture.
 * Uses fixture.mode when fixtures-fix recorded the live choice.
 * Otherwise BLA when |scale| ≤ 1e-20 (including f64 underflow).
 */
export function preferredMode(fixture) {
  const pinned = String(fixture?.mode || '').toUpperCase();
  if (pinned === 'BLA' || pinned === 'PT') return pinned;
  const text = String(fixture?.scale ?? '').trim();
  const s = Number(text);
  if (!(s > 0) || !Number.isFinite(s)) {
    if (/e\s*-/i.test(text)) return 'BLA';
    return 'PT';
  }
  return s <= AUTO_BLA_SCALE ? 'BLA' : 'PT';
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
