<script>
	import Header from './Header.svelte';
	import Viewer from './Viewer.svelte';
	import Footer from './Footer.svelte';

	let showLoc = 'center (-0.75, 0) scale 3';
	let onReset = () => {};
	let showIters = 2048;
	let showDigits = 20;
	let showMode = 'PT';
	let showTiming = '…';
	let coloring = 'smooth';
	let useScout = true;
	let onBumpIters = (_dir) => {};
	let onBumpDigits = (_dir) => {};
	let onColoringChange = () => {};
	let onModeChange = () => {};
	let onScoutChange = () => {};
</script>

<main>
	<Header {showLoc} {onReset} />
	<Viewer
		bind:showLoc
		bind:onReset
		bind:showIters
		bind:showDigits
		bind:showMode
		bind:showTiming
		bind:coloring
		bind:useScout
		bind:onBumpIters
		bind:onBumpDigits
		bind:onColoringChange
		bind:onModeChange
		bind:onScoutChange
	/>
	<Footer
		{showIters}
		{showDigits}
		bind:showMode
		{showTiming}
		bind:coloring
		bind:useScout
		{onBumpIters}
		{onBumpDigits}
		{onColoringChange}
		{onModeChange}
		{onScoutChange}
	/>
</main>

<style>
	:global(html, body) {
		margin: 0;
		overflow: hidden;
		background-color: #0a0a0a;
		height: 100%;
	}
	main {
		display: flex;
		flex-direction: column;
		height: 100vh;
		height: 100dvh;
		max-height: 100dvh;
		min-height: 0;
		overflow: hidden;
	}
</style>
