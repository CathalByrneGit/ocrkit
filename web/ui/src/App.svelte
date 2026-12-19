<script lang="ts">
  import { onMount } from "svelte";
  import { TopBar, ThemeToggle, Chip } from "@kenn-io/kit-ui";
  import { initTheme } from "@kenn-io/kit-ui";
  import { api, type Info, type ModelsResponse } from "./api";
  import ProcessView from "./ProcessView.svelte";
  import ModelsView from "./ModelsView.svelte";
  import HubView from "./HubView.svelte";

  const tabs = [
    { id: "process", label: "Process" },
    { id: "models", label: "Models" },
    { id: "hub", label: "Hugging Face" },
  ];
  let active = $state(location.hash.slice(1) || "process");
  let info = $state<Info | null>(null);
  let models = $state<ModelsResponse | null>(null);

  async function refreshModels() {
    models = await api<ModelsResponse>("/api/models");
  }

  onMount(() => {
    initTheme();
    api<Info>("/api/info").then((i) => (info = i));
    refreshModels();
  });

  $effect(() => {
    history.replaceState(null, "", "#" + active);
  });
</script>

<div class="shell">
  <TopBar {tabs} bind:active ariaLabel="ocrkit sections">
    {#snippet left()}
      <span class="brand"><span class="mark" aria-hidden="true">◆</span> ocrkit</span>
    {/snippet}
    {#snippet right()}
      {#if info}
        <span class="meta">
          <Chip size="xs" tone="muted" uppercase={false}>v{info.version}</Chip>
          <Chip size="xs" tone="muted" uppercase={false} title="ONNX runtime version and CPU kernel">goonnx {info.goonnx} · {info.kernel}</Chip>
          {#if info.offline}<Chip size="xs" tone="warning">offline</Chip>{/if}
        </span>
      {/if}
      <ThemeToggle size="sm" />
    {/snippet}
  </TopBar>

  <main>
    {#if active === "models"}
      <ModelsView {models} {info} onchange={refreshModels} />
    {:else if active === "hub"}
      <HubView {info} oninstalled={refreshModels} />
    {:else}
      <ProcessView {info} {models} onmodels={refreshModels} />
    {/if}
  </main>
</div>
