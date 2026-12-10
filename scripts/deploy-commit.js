#!/usr/bin/env node
/**
 * Build and publish an exact git commit without touching the current working tree.
 *
 * Usage:
 *   npm run deploy:commit -- [commit] [--dry-run]
 *
 * commit defaults to HEAD. --dry-run builds in isolation and skips gh-pages.
 */
'use strict';

const { spawnSync, execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

function fail(message) {
	console.error(message);
	process.exit(1);
}

function git(args, opts = {}) {
	return execFileSync('git', args, {
		encoding: 'utf8',
		cwd: opts.cwd,
		stdio: opts.stdio || ['ignore', 'pipe', 'pipe']
	}).trim();
}

function run(command, args, opts = {}) {
	const result = spawnSync(command, args, {
		stdio: 'inherit',
		cwd: opts.cwd,
		env: opts.env || process.env
	});
	if (result.error) throw result.error;
	if (result.status !== 0) {
		const err = new Error(`${command} ${args.join(' ')} failed with code ${result.status}`);
		err.status = result.status;
		throw err;
	}
}

function tryRun(command, args, opts = {}) {
	const result = spawnSync(command, args, {
		stdio: 'inherit',
		cwd: opts.cwd,
		env: opts.env || process.env
	});
	if (result.error) throw result.error;
	return result.status === 0;
}

function parseArgs(argv) {
	const args = { commit: 'HEAD', dryRun: false };
	for (const arg of argv) {
		if (arg === '--dry-run') args.dryRun = true;
		else if (arg === '--help' || arg === '-h') args.help = true;
		else if (arg.startsWith('-')) fail(`Unknown option: ${arg}`);
		else args.commit = arg;
	}
	return args;
}

function usage() {
	console.log(`Deploy an exact git commit without changing the current folder.

Usage:
  npm run deploy:commit -- [commit] [--dry-run]

  commit     Any git revision (SHA, tag, branch, HEAD). Defaults to HEAD.
  --dry-run  Check out, install, and build in a temp worktree; skip publish.
`);
}

function locksMatch(root, sha) {
	const currentLock = path.join(root, 'package-lock.json');
	const currentModules = path.join(root, 'node_modules');
	if (!fs.existsSync(currentLock) || !fs.existsSync(currentModules)) return false;
	let targetLock;
	try {
		targetLock = execFileSync('git', ['show', `${sha}:package-lock.json`], {
			cwd: root,
			encoding: 'utf8',
			stdio: ['ignore', 'pipe', 'pipe']
		});
	} catch {
		return false;
	}
	return fs.readFileSync(currentLock, 'utf8') === targetLock;
}

function installDeps(root, worktree, sha) {
	if (locksMatch(root, sha)) {
		fs.symlinkSync(path.join(root, 'node_modules'), path.join(worktree, 'node_modules'), 'dir');
		console.log('Reused current node_modules (package-lock.json matches).');
		return;
	}

	const hasLock = fs.existsSync(path.join(worktree, 'package-lock.json'));
	const cmd = hasLock ? 'ci' : 'install';
	console.log(`Installing dependencies with npm ${cmd}…`);
	if (tryRun('npm', [cmd, '--no-audit', '--no-fund'], { cwd: worktree })) return;

	console.log(`Retrying npm ${cmd} with --legacy-peer-deps…`);
	run('npm', [cmd, '--no-audit', '--no-fund', '--legacy-peer-deps'], { cwd: worktree });
}

function cleanup(root, worktree, parent) {
	if (worktree) {
		try {
			git(['worktree', 'remove', '--force', worktree], { cwd: root });
		} catch {
			try {
				fs.rmSync(worktree, { recursive: true, force: true });
			} catch {
				// Best-effort cleanup.
			}
			try {
				git(['worktree', 'prune'], { cwd: root });
			} catch {
				// Ignore prune failures.
			}
		}
	}
	if (parent) {
		try {
			fs.rmSync(parent, { recursive: true, force: true });
		} catch {
			// Best-effort cleanup.
		}
	}
}

function main() {
	const args = parseArgs(process.argv.slice(2));
	if (args.help) {
		usage();
		return;
	}

	const root = git(['rev-parse', '--show-toplevel'], { cwd: process.cwd() });
	let sha;
	try {
		sha = git(['rev-parse', '--verify', `${args.commit}^{commit}`], { cwd: root });
	} catch {
		fail(`Not a git commit: ${args.commit}`);
	}

	const short = sha.slice(0, 7);
	const subject = git(['log', '-1', '--format=%s', sha], { cwd: root });
	console.log(`Deploying ${short} ${subject}`);
	if (args.dryRun) console.log('Dry run: will build only, without publishing.');

	const parent = fs.mkdtempSync(path.join(os.tmpdir(), 'deep-mandelbrot-deploy-'));
	const worktree = path.join(parent, short);

	const onSignal = (signal) => {
		cleanup(root, worktree, parent);
		process.exit(signal === 'SIGINT' ? 130 : 1);
	};
	process.on('SIGINT', onSignal);
	process.on('SIGTERM', onSignal);

	try {
		git(['worktree', 'add', '--detach', worktree, sha], { cwd: root });
		installDeps(root, worktree, sha);

		const pkg = JSON.parse(fs.readFileSync(path.join(worktree, 'package.json'), 'utf8'));
		if (!pkg.scripts || !pkg.scripts.build) {
			throw new Error(`Commit ${short} has no npm build script`);
		}

		console.log('Building…');
		run('npm', ['run', 'build'], { cwd: worktree });

		const publicDir = path.join(worktree, 'public');
		if (!fs.existsSync(path.join(publicDir, 'index.html'))) {
			throw new Error(`Build did not produce ${publicDir}/index.html`);
		}

		if (args.dryRun) {
			const buildDir = path.join(publicDir, 'build');
			const built = fs.existsSync(buildDir) ? fs.readdirSync(buildDir) : [];
			console.log(`Dry run build ready: ${built.join(', ') || '(no public/build)'}`);
		} else {
			const ghPages = path.join(root, 'node_modules', '.bin', 'gh-pages');
			if (!fs.existsSync(ghPages)) {
				throw new Error('gh-pages is not installed in the current project');
			}
			console.log('Publishing…');
			run(ghPages, ['-d', publicDir, '-m', `Deploy ${short} ${subject}`], { cwd: root });
		}

		console.log('Current folder left unchanged.');
	} finally {
		process.off('SIGINT', onSignal);
		process.off('SIGTERM', onSignal);
		cleanup(root, worktree, parent);
	}
}

try {
	main();
} catch (err) {
	console.error(err.message || err);
	process.exit(1);
}
