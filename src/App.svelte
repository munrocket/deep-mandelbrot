<script>
	import Header from './Header.svelte';
	import Viewer from './Viewer.svelte';
	import Footer from './Footer.svelte';
	import Guide from './Guide.svelte';

	let showLoc = 'center (-0.75, 0) scale 2';
	let onReset = () => {};
	let showIters = 2048;
	let showMode = 'PT';
	let showTiming = '…';
	let coloring = 'smooth';
	let onBumpIters = (_dir) => {};
	let onColoringChange = () => {};
	let guideOpen = false;

	function openGuide() {
		guideOpen = true;
	}

	function closeGuide() {
		guideOpen = false;
	}
</script>

<main>
	<Header {showLoc} {onReset} onOpenGuide={openGuide} />
	<Viewer
		bind:showLoc
		bind:onReset
		bind:showIters
		bind:showMode
		bind:showTiming
		bind:coloring
		bind:onBumpIters
		bind:onColoringChange
	/>
	<Footer
		{showIters}
		{showMode}
		{showTiming}
		bind:coloring
		{onBumpIters}
		{onColoringChange}
	/>
	<Guide open={guideOpen} onClose={closeGuide} />
</main>

<style>
	:global(html) {
		box-sizing: border-box;
	}
	:global(html, body) {
		margin: 0;
		overflow: hidden;
		overscroll-behavior: none;
		background-color: #0a0a0a;
		height: 100%;
		touch-action: none;
		/* Match Bulma 0.7 body stack (purged from local bulma.css). */
		font-family: BlinkMacSystemFont, -apple-system, "Segoe UI", "Roboto", "Oxygen",
			"Ubuntu", "Cantarell", "Fira Sans", "Droid Sans", "Helvetica Neue", "Helvetica",
			"Arial", sans-serif;
	}
	:global(*, *::before, *::after) {
		box-sizing: inherit;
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
