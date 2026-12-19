#!/usr/bin/env node
/**
 * Production deploy: optionally refresh goldens, then build and publish.
 *
 * If test/timings.json is not in HEAD, runs make-screenshots first.
 */
'use strict';

const { spawnSync } = require('child_process');
const path = require('path');
const { ensureScreenshotsIfNeeded } = require('./predeploy-screenshots');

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

async function main() {
	const root = path.join(__dirname, '..');
	await ensureScreenshotsIfNeeded({ cwd: root, commit: 'HEAD' });

	console.log('Building production bundle…');
	run('npm', ['run', 'build'], {
		cwd: root,
		env: { ...process.env, GPU_TIMERS: '0' },
	});
	run('npx', ['gh-pages', '-d', 'public'], { cwd: root });
	run('git', ['checkout', '--', 'public/sw.js', 'public/index.html'], { cwd: root });
}

main().catch((err) => {
	console.error(err.message || err);
	process.exit(1);
});
