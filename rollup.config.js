import fs from 'fs';
import path from 'path';
import { execSync } from 'child_process';
import svelte from 'rollup-plugin-svelte';
import resolve from '@rollup/plugin-node-resolve';
import commonjs from '@rollup/plugin-commonjs';
import livereload from 'rollup-plugin-livereload';
import { terser } from 'rollup-plugin-terser';

const production = !process.env.ROLLUP_WATCH;
// Opt-in only: LIVE_RELOAD=1. Default off — phones hit :35729 without the mkcert
// CA and Safari logs "certificate is invalid" / TLS errors (WebGPU still needs :8443 HTTPS).
const enableLiveReload = !production && process.env.LIVE_RELOAD === '1';

function livereloadOptions() {
	const { ensureCerts } = require('./scripts/certs.js');
	const { keyPath, certPath } = ensureCerts();
	return {
		watch: 'public',
		https: {
			key: fs.readFileSync(keyPath),
			cert: fs.readFileSync(certPath),
		},
	};
}

/** `__ENABLE_GPU_TIMESTAMPS__` → false when GPU_TIMERS=0 (npm run deploy). */
function defineGpuTimestamps() {
	const enabled = process.env.GPU_TIMERS !== '0';
	return {
		name: 'define-gpu-timestamps',
		transform(code) {
			if (!code.includes('__ENABLE_GPU_TIMESTAMPS__')) return null;
			console.log(`gpu timestamps: ${enabled ? 'on' : 'off'}`);
			return {
				code: code.replace(/\b__ENABLE_GPU_TIMESTAMPS__\b/g, enabled ? 'true' : 'false'),
				map: { mappings: '' }
			};
		}
	};
}

/** Strip WGSL comments & redundant whitespace inside /* wgsl *\/ template literals. */
function minifyWgsl() {
	return {
		name: 'minify-wgsl',
		transform(code, id) {
			if (!id.endsWith('.wgsl.js')) return null;
			const out = code.replace(/\/\*\s*wgsl\s*\*\/\s*`([^`]*)`/g, (_m, body) => {
				const min = body
					.replace(/\/\*[\s\S]*?\*\//g, '')
					.replace(/\/\/[^\n]*/g, '')
					.split('\n')
					.map((line) => line.trim().replace(/[ \t]+/g, ' '))
					.filter(Boolean)
					.join('\n');
				return '`\n' + min + '\n`';
			});
			return { code: out, map: { mappings: '' } };
		}
	};
}

/** Remove stale JS/sourcemap files in public/build before writing fresh ES chunks (keep bulma.css). */
function cleanBuildDir() {
	return {
		name: 'clean-build-dir',
		buildStart() {
			const dir = path.resolve(__dirname, 'public/build');
			if (!fs.existsSync(dir)) return;
			for (const name of fs.readdirSync(dir)) {
				if (name.endsWith('.js') || name.endsWith('.map')) {
					fs.unlinkSync(path.join(dir, name));
				}
			}
		}
	};
}

/** Stamp public/sw.js CACHE so each deploy installs a new SW and drops old caches. */
function stampServiceWorker() {
	return {
		name: 'stamp-service-worker',
		writeBundle() {
			const swPath = path.resolve(__dirname, 'public/sw.js');
			let sha = 'nogit';
			try {
				sha = execSync('git rev-parse --short HEAD', { encoding: 'utf8' }).trim();
			} catch {
				// Not a git checkout (or git missing) — still unique via timestamp.
			}
			const cache = `deepmandel-${sha}-${Date.now().toString(36)}`;
			const src = fs.readFileSync(swPath, 'utf8');
			const next = src.replace(
				/const CACHE = '[^']*';/,
				`const CACHE = '${cache}';`
			);
			if (next === src) {
				throw new Error('stamp-service-worker: CACHE declaration not found in public/sw.js');
			}
			fs.writeFileSync(swPath, next);
			console.log(`stamped service worker CACHE → ${cache}`);
		}
	};
}

const resolveJampary = {
	name: 'resolve-jampary',
	resolveId(id) {
		if (id === 'jampary' || id === 'jampary/mandel' || id === 'jampary/math') {
			const file = id === 'jampary' ? 'jampary.esm.js'
				: id === 'jampary/mandel' ? 'mandel.esm.js'
				: 'math.esm.js';
			const subPath = path.resolve(__dirname, 'third_party/jampary/dist', file);
			if (fs.existsSync(subPath)) return subPath;
			return path.resolve(__dirname, 'node_modules/jampary/dist', file);
		}
		return null;
	}
};

const appConfig = {
	input: 'src/app.js',
	output: {
		sourcemap: !production,
		format: 'es',
		dir: 'public/build',
		entryFileNames: 'bundle.js',
		chunkFileNames: '[name]-[hash].js',
	},
	plugins: [
		production && cleanBuildDir(),
		defineGpuTimestamps(),
		production && minifyWgsl(),

		// Allow `import data from './file.json'`.
		{
			name: 'json',
			transform(code, id) {
				if (!id.endsWith('.json')) return null;
				return {
					code: `export default ${code};\n`,
					map: { mappings: '' }
				};
			}
		},

		// rollup-plugin-svelte@5 resolves bare imports via require-relative, which
		// throws on packages whose "exports" omit ./package.json (jampary).
		resolveJampary,

		svelte({
			dev: !production,
			// Extract component <style> → public/build/bundle.css (linked from index.html).
			// Do not use css: false — that discards styles in rollup-plugin-svelte@5.
			css: (css) => {
				if (!production) {
					css.write('public/build/bundle.css');
					return;
				}
				const CleanCSS = require('clean-css');
				const min = new CleanCSS({ level: 2 }).minify(css.code);
				if (min.errors && min.errors.length) {
					throw new Error(min.errors.join('\n'));
				}
				fs.mkdirSync(path.resolve(__dirname, 'public/build'), { recursive: true });
				fs.writeFileSync(path.resolve(__dirname, 'public/build/bundle.css'), min.styles);
			}
		}),

		resolve({
			browser: true,
			dedupe: ['svelte']
		}),
		commonjs(),

		!production && serve(),
		enableLiveReload && livereload(livereloadOptions()),
		production && terser({ module: true }),
		production && stampServiceWorker(),
		syncAppPreload()
	],
	watch: {
		clearScreen: false
	}
};

const workerConfig = {
	input: 'src/deepzoom/cpu.worker.js',
	output: {
		sourcemap: !production,
		format: 'iife',
		file: 'public/build/cpu.worker.js',
		inlineDynamicImports: true,
	},
	plugins: [
		resolveJampary,
		resolve({ browser: true }),
		commonjs(),
		production && terser({ toplevel: true }),
	],
	watch: {
		clearScreen: false
	}
};

export default [appConfig, workerConfig];

/** Keep index.html's modulepreload on the chunk this build's bundle.js imports. */
function syncAppPreload() {
	return {
		name: 'sync-app-preload',
		writeBundle() {
			const { syncPreload } = require('./scripts/sync-preload.js');
			const chunk = syncPreload(
				path.resolve(__dirname, 'public/index.html'),
				path.resolve(__dirname, 'public/build'),
			);
			console.log(`modulepreload → ${chunk}`);
		}
	};
}

function serve() {
	let started = false;

	return {
		writeBundle() {
			if (!started) {
				started = true;
				require('child_process').spawn('npm', ['run', 'start', '--', '--dev'], {
					stdio: ['ignore', 'inherit', 'inherit'],
					shell: true
				});
			}
		}
	};
}
