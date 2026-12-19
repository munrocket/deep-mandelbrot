<script>
	import Header from './Header.svelte';
	import Viewer from './Viewer.svelte';
	import Footer from './Footer.svelte';

	import { onMount } from 'svelte';

	let showLoc = 'center (-0.75, 0) scale 2';
	let onReset = () => {};
	let showIters = 2048;
	let showAlgo = 'PT';
	let showFloat = '';
	let showTiming = '…';
	let coloring = 'smooth';
	let onBumpIters = (_dir) => {};
	let onColoringChange = () => {};
	let guideOpen = false;
	let GuideComponent = null;
	let guidePromise = null;
	let autopilotActive = false;
	let onToggleAutopilot = () => {};

	function openGuide() {
		if (autopilotActive) onToggleAutopilot();
		guideOpen = true;
		if (!GuideComponent && !guidePromise) {
			guidePromise = import('./Guide.svelte').then((m) => {
				GuideComponent = m.default;
			});
		}
	}

	function closeGuide() {
		guideOpen = false;
	}

	function onKeyDown(e) {
		if (e.code !== 'Space' && e.key !== ' ') return;
		const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
		if (tag === 'input' || tag === 'textarea' || tag === 'select' || (e.target && e.target.isContentEditable)) {
			return;
		}
		if (guideOpen) return;
		e.preventDefault();
		onToggleAutopilot();
	}

	onMount(() => {
		window.addEventListener('keydown', onKeyDown);
		return () => window.removeEventListener('keydown', onKeyDown);
	});
</script>

<main>
	<Header
		{showLoc}
		{onReset}
		onOpenGuide={openGuide}
		{autopilotActive}
		{onToggleAutopilot}
	/>
	<Viewer
		bind:showLoc
		bind:onReset
		bind:showIters
		bind:showAlgo
		bind:showFloat
		bind:showTiming
		bind:coloring
		bind:onBumpIters
		bind:onColoringChange
		bind:autopilotActive
		bind:onToggleAutopilot
	/>
	<Footer
		{showIters}
		{showAlgo}
		{showFloat}
		{showTiming}
		bind:coloring
		{onBumpIters}
		{onColoringChange}
	/>
	{#if GuideComponent}
		<svelte:component this={GuideComponent} open={guideOpen} onClose={closeGuide} />
	{/if}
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
