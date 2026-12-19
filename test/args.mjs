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

import { autoAlgoForView } from '../src/deepzoom/index.js';

/**
 * Algo the interactive app would run for this fixture.
 * Uses JSON "algo" when make-screenshots recorded the live raw-URL render.
 * Falls back to algo= in the fixture URL, then autoAlgoForView(scale, iters).
 */
export function preferredAlgo(fixture) {
  const pinned = String(fixture?.algo || '').toUpperCase();
  if (pinned === 'BQA' || pinned === 'BLA' || pinned === 'PT') return pinned;
  const hash = String(fixture?.url || '').split('#')[1] || '';
  if (hash) {
    try {
      const fromUrl = String(new URLSearchParams(hash).get('algo') || '').toUpperCase();
      if (fromUrl === 'BQA' || fromUrl === 'BLA' || fromUrl === 'PT') return fromUrl;
    } catch {
      /* fall through */
    }
  }
  return autoAlgoForView(fixture?.scale, fixture?.iters | 0);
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
