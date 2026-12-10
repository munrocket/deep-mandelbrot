import path from 'path';
import svelte from 'rollup-plugin-svelte';
import resolve from '@rollup/plugin-node-resolve';
import commonjs from '@rollup/plugin-commonjs';
import livereload from 'rollup-plugin-livereload';
import { terser } from 'rollup-plugin-terser';

const production = !process.env.ROLLUP_WATCH;

/** Resolve @naviary/bigdecimal before the svelte plugin, which probes package.json. */
function resolveNaviaryBigdecimal() {
	const entry = path.resolve(__dirname, 'node_modules/@naviary/bigdecimal/dist/index.js');
	return {
		name: 'resolve-naviary-bigdecimal',
		resolveId(id) {
			if (id === '@naviary/bigdecimal') return entry;
			return null;
		}
	};
}

export default {
	input: 'src/app.js',
	output: {
		sourcemap: !production,
		format: 'iife',
		name: 'app',
		file: 'public/build/bundle.js'
	},
	plugins: [
		resolveNaviaryBigdecimal(),

		svelte({
			dev: !production,
			// Extract component <style> → public/build/bundle.css (linked from index.html).
			// Do not use css: false — that discards styles in rollup-plugin-svelte@5.
			css: (css) => {
				css.write('public/build/bundle.css');
			}
		}),

		resolve({
			browser: true,
			dedupe: ['svelte']
		}),
		commonjs(),

		!production && serve(),
		!production && livereload('public'),
		production && terser()
	],
	watch: {
		clearScreen: false
	}
};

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
