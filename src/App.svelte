<script>
	import Header from './Header.svelte';
	import Viewer from './Viewer.svelte';

	let showCenter = 'center (-0.75, 0)';
	let showScale = 'scale 3';
	let onReset = () => {};
</script>

<main>
	<Header {showCenter} {showScale} {onReset} />
	<Viewer bind:showCenter bind:showScale bind:onReset />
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
