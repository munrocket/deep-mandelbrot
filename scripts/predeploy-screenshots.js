#!/usr/bin/env node
/**
 * If test/timings.json is not in the commit being deployed, rebuild, serve,
 * and run make-screenshots so goldens/timings are refreshed before publish.
 *
 * Usage:
 *   node scripts/predeploy-screenshots.js [commit]
 *
 * commit defaults to HEAD. cwd is the checkout to capture.
 */
'use strict';

const { spawn, spawnSync, execFileSync } = require('child_process');
const fs = require('fs');
const https = require('https');
const path = require('path');

const TIMINGS_REL = 'test/timings.json';
const PREFERRED_PORT = Number(process.env.PREDEPLOY_PORT) || 18443;

function fail(message) {
	console.error(message);
	process.exit(1);
}

function git(args, cwd) {
	return execFileSync('git', args, {
		encoding: 'utf8',
		cwd,
		stdio: ['ignore', 'pipe', 'pipe'],
	}).trim();
}

function run(command, args, opts = {}) {
	const result = spawnSync(command, args, {
		stdio: 'inherit',
		cwd: opts.cwd,
		env: opts.env || process.env,
	});
	if (result.error) throw result.error;
	if (result.status !== 0) {
		const err = new Error(`${command} ${args.join(' ')} failed with code ${result.status}`);
		err.status = result.status;
		throw err;
	}
}

function timingsTouchedInCommit(cwd, rev) {
	const names = git(['log', '-1', '--name-only', '--pretty=format:', rev], cwd);
	return names.split('\n').map((s) => s.trim()).includes(TIMINGS_REL);
}

function fetchOk(url) {
	return new Promise((resolve) => {
		const req = https.get(url, { rejectUnauthorized: false }, (res) => {
			res.resume();
			resolve(res.statusCode === 200);
		});
		req.on('error', () => resolve(false));
		req.setTimeout(1500, () => {
			req.destroy();
			resolve(false);
		});
	});
}

function waitForServer(base, child, timeoutMs = 30000) {
	const start = Date.now();
	return new Promise((resolve, reject) => {
		const tick = async () => {
			if (child.exitCode != null) {
				reject(new Error(`HTTPS server exited with code ${child.exitCode}`));
				return;
			}
			if (await fetchOk(`${base}/build/bundle.js`)) {
				resolve();
				return;
			}
			if (Date.now() - start > timeoutMs) {
				reject(new Error(`HTTPS server did not become ready at ${base}`));
				return;
			}
			setTimeout(tick, 200);
		};
		tick();
	});
}

async function listenOnFreePort(cwd) {
	for (let port = PREFERRED_PORT; port < PREFERRED_PORT + 20; port++) {
		const child = spawn('npm', ['start'], {
			cwd,
			env: { ...process.env, PORT: String(port) },
			stdio: ['ignore', 'inherit', 'inherit'],
		});
		const base = `https://localhost:${port}`;
		try {
			await waitForServer(base, child, 10000);
			return { child, port, base };
		} catch {
			stopServer(child);
		}
	}
	throw new Error(`Could not start HTTPS server on ports ${PREFERRED_PORT}–${PREFERRED_PORT + 19}`);
}

function stopServer(child) {
	if (!child || child.exitCode != null) return;
	try { child.kill('SIGTERM'); } catch { /* ignore */ }
}

async function ensureScreenshotsIfNeeded({ cwd, commit = 'HEAD' } = {}) {
	const root = cwd || process.cwd();
	let sha;
	try {
		sha = git(['rev-parse', '--verify', `${commit}^{commit}`], root);
	} catch {
		throw new Error(`Not a git commit: ${commit}`);
	}
	const short = sha.slice(0, 7);
	if (timingsTouchedInCommit(root, sha)) {
		console.log(`${TIMINGS_REL} is in ${short}; skipping make-screenshots.`);
		return false;
	}

	console.log(`${TIMINGS_REL} not in ${short}; running make-screenshots before deploy.`);
	const pkgPath = path.join(root, 'package.json');
	if (!fs.existsSync(pkgPath)) {
		throw new Error(`No package.json in ${root}`);
	}
	const pkg = JSON.parse(fs.readFileSync(pkgPath, 'utf8'));
	if (!pkg.scripts || !pkg.scripts['make-screenshots'] || !pkg.scripts.build || !pkg.scripts.start) {
		throw new Error(`Commit ${short} cannot run make-screenshots (missing build/start/make-screenshots scripts)`);
	}

	console.log('Building capture bundle (GPU timers on)…');
	const captureEnv = { ...process.env };
	delete captureEnv.GPU_TIMERS;
	run('npm', ['run', 'build'], { cwd: root, env: captureEnv });

	const server = await listenOnFreePort(root);
	try {
		await waitForServer(server.base, server.child);
		console.log(`Capturing goldens from ${server.base}…`);
		run('npm', ['run', 'make-screenshots', '--', `--base=${server.base}`], { cwd: root });
	} finally {
		stopServer(server.child);
	}
	return true;
}

async function main() {
	const commit = process.argv[2] && !process.argv[2].startsWith('-')
		? process.argv[2]
		: 'HEAD';
	if (process.argv.includes('--help') || process.argv.includes('-h')) {
		console.log(`Refresh fixture goldens before deploy when timings.json is absent from the commit.

Usage:
  node scripts/predeploy-screenshots.js [commit]
`);
		return;
	}
	await ensureScreenshotsIfNeeded({ cwd: process.cwd(), commit });
}

module.exports = { ensureScreenshotsIfNeeded, timingsTouchedInCommit };

if (require.main === module) {
	main().catch((err) => {
		fail(err.message || err);
	});
}
