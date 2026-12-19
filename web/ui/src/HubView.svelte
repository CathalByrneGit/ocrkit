<script lang="ts">
  import { Button, Card, Checkbox, Chip, EmptyState, Notice, SearchInput, Spinner } from "@kenn-io/kit-ui";
  import { ExternalLink, Download, Heart, HardDrive, PackagePlus } from "@lucide/svelte";
  import type { HubModel, Info, Installed, RepoFiles } from "./api";
  import { api, compact, mb, postJSON } from "./api";

  interface Props { info: Info | null; oninstalled: () => void }
  let { info, oninstalled }: Props = $props();

  let query = $state("paddleocr");
  let all = $state(false);
  let searching = $state(false);
  let error = $state("");
  let hits = $state<HubModel[] | null>(null);
  let selected = $state<HubModel | null>(null);
  let files = $state<RepoFiles | null>(null);
  let filesError = $state("");
  let chosen = $state<Record<string, boolean>>({});
  let installing = $state(false);
  let installed = $state<Installed | null>(null);
  let installError = $state("");

  // Model files, character lists and configs; not checksums or model cards.
  const wanted = (p: string) => /\.(onnx|txt|json|ya?ml)$/i.test(p) && !/(^|\/)(md5sums|sha256sums|checksums?)[^/]*$|(^|\/)(readme|license|notice)[^/]*$/i.test(p);
  // Encoder-decoder and vision-language models don't run yet.
  const likelyUnsupported = (m: HubModel) => m.pipeline_tag === "image-text-to-text" || /(^|[-_/])(vl|trocr|donut|nrtr)([-_.]|$)/i.test(m.id);
  const picked = $derived(Object.keys(chosen).filter((k) => chosen[k]));
  const totalSize = $derived(files?.files.reduce((n, f) => n + f.size, 0) ?? 0);
  const onnxFiles = $derived(files?.files.filter((f) => f.path.endsWith(".onnx")) ?? []);
  const onnxCount = $derived(onnxFiles.length);
  const onnxSize = $derived(onnxFiles.reduce((n, f) => n + f.size, 0));
  const pickedSize = $derived(files?.files.filter((f) => chosen[f.path]).reduce((n, f) => n + f.size, 0) ?? 0);

  async function search() {
    searching = true;
    error = "";
    try {
      hits = await api<HubModel[]>(`/api/hub/search?q=${encodeURIComponent(query)}${all ? "&all=1" : ""}`);
      if (hits.length) select(hits[0]);
      else selected = null;
    } catch (e) {
      error = (e as Error).message;
    } finally {
      searching = false;
    }
  }

  async function select(m: HubModel) {
    selected = m;
    files = null;
    filesError = "";
    installed = null;
    installError = "";
    try {
      const r = await api<RepoFiles>(`/api/hub/files?repo=${encodeURIComponent(m.id)}`);
      if (selected?.id !== m.id) return;
      files = r;
      chosen = Object.fromEntries(r.files.map((f) => [f.path, wanted(f.path) && f.size < 300e6]));
    } catch (e) {
      filesError = (e as Error).message;
    }
  }

  async function install() {
    if (!selected) return;
    installing = true;
    installError = "";
    try {
      installed = await postJSON<Installed>("/api/hub/install", { repo: selected.id, patterns: picked });
      oninstalled();
    } catch (e) {
      installError = (e as Error).message;
    } finally {
      installing = false;
    }
  }

  $effect(() => {
    if (hits === null) search();
  });
</script>

<div class="stack">
  <div class="row searchbar">
    <SearchInput bind:value={query} placeholder="Search ONNX models: paddleocr, layout, table, ocr…" block
      onkeydown={(e) => e.key === "Enter" && search()} ariaLabel="Search Hugging Face" />
    <Checkbox bind:checked={all} label="Include repos not tagged ONNX" />
    <Button tone="info" surface="solid" busy={searching} onclick={search}>Search</Button>
  </div>
  {#if error}<Notice tone="error" message={error} />{/if}

  <div class="layout">
    <Card level="raised" padding="sm" title={hits ? `${hits.length} result${hits.length === 1 ? "" : "s"}` : "Results"} class="results">
      {#if hits === null}
        <div class="center"><Spinner label="Searching" /></div>
      {:else if !hits.length}
        <EmptyState title="No models found" description="Try a broader query, or include repos not tagged ONNX." />
      {:else}
        <ul class="hits" aria-label="Search results">
          {#each hits as m (m.id)}
            <li class={["hit", selected?.id === m.id && "on"]}>
              <button type="button" class="pick" aria-current={selected?.id === m.id ? "true" : undefined} onclick={() => select(m)}>
                <span class="id">{m.id}</span>
                <span class="sub">
                  {#if likelyUnsupported(m)}<Chip size="xs" tone="warning" uppercase={false} title="Encoder-decoder and vision-language models don't run on goonnx yet">likely unsupported</Chip>
                  {:else if m.pipeline_tag}<Chip size="xs" tone="muted" uppercase={false}>{m.pipeline_tag}</Chip>{/if}
                  <span class="muted stat"><Download size={11} /> {compact(m.downloads)}</span>
                  <span class="muted stat"><Heart size={11} /> {m.likes}</span>
                  {#if m.used_storage}<span class="muted stat" title="Storage on Hugging Face (all files and revisions)"><HardDrive size={11} /> {mb(m.used_storage)}</span>{/if}
                </span>
              </button>
              <a class="ext open" href={m.url} target="_blank" rel="noopener" title="Open {m.id} on Hugging Face" aria-label="Open {m.id} on Hugging Face">
                <ExternalLink size={15} />
              </a>
            </li>
          {/each}
        </ul>
      {/if}
    </Card>

    <Card level="raised" class="detail">
      {#if !selected}
        <EmptyState title="Pick a repository" description="Its files are listed here; install the ONNX models you want." />
      {:else}
        <div class="stack">
          <div>
            <h2 class="title">{selected.id}</h2>
            <a class="ext" href={selected.url} target="_blank" rel="noopener">{selected.url} <ExternalLink size={13} /></a>
          </div>
          {#if likelyUnsupported(selected)}
            <Notice tone="warning" variant="inline" message="This looks like an encoder-decoder or vision-language model. ocrkit runs detector + CTC recogniser pairs, so it probably won't read with this one." />
          {/if}
          <div class="row">
            {#if selected.pipeline_tag}<Chip size="sm" tone="info" uppercase={false}>{selected.pipeline_tag}</Chip>{/if}
            <span class="muted small">{selected.downloads.toLocaleString()} downloads · {selected.likes} likes{selected.used_storage ? ` · ${mb(selected.used_storage)} on Hugging Face` : ""} · updated {new Date(selected.lastModified).toLocaleDateString()}</span>
          </div>
          {#if selected.tags?.length}
            <div class="row tags">
              {#each selected.tags.filter((t) => !t.includes(":")).slice(0, 16) as t}<Chip size="xs" tone="neutral" uppercase={false}>{t}</Chip>{/each}
            </div>
          {/if}

          <h3 class="section-title">Files {#if files}<span class="muted mono">@{files.revision.slice(0, 7)}</span>
            <span class="muted totals">{files.files.length} files · {mb(totalSize)} · {onnxCount} ONNX ({mb(onnxSize)})</span>{/if}</h3>
          {#if filesError}
            <Notice tone="error" variant="inline" message={filesError} />
          {:else if !files}
            <div class="center"><Spinner label="Listing files" /></div>
          {:else}
            <ul class="files">
              {#each files.files as f}
                <li>
                  <Checkbox bind:checked={chosen[f.path]}>
                    <code class={[!wanted(f.path) && "muted"]}>{f.path}</code>
                  </Checkbox>
                  <span class="muted size">{mb(f.size)}</span>
                  <a class="ext" href="{files.url}/blob/{files.revision}/{f.path}" target="_blank" rel="noopener" aria-label="Open {f.path} on Hugging Face"><ExternalLink size={12} /></a>
                </li>
              {/each}
            </ul>
            <div class="row">
              <Button tone="info" surface="solid" busy={installing} busyLabel="Downloading" disabled={!picked.length} onclick={install}>
                <PackagePlus size={16} /> Install {picked.length} file{picked.length === 1 ? "" : "s"} ({mb(pickedSize)})
              </Button>
              <span class="muted hint">Each .onnx file is checked against goonnx's operator set.</span>
            </div>
            {#if installError}<Notice tone="error" variant="inline" message={installError} />{/if}
            {#if installed}
              {@const bad = (installed.models ?? []).filter((m) => !m.compatible)}
              <Notice
                tone={bad.length ? "warning" : "success"}
                title="Installed {installed.files.length} file(s)"
                message={bad.length
                  ? `${bad.length} model(s) use operators goonnx does not support yet: ${[...new Set(bad.flatMap((m) => m.unsupported ?? []))].join(", ")}`
                  : (installed.models ?? []).length ? "Every model runs on goonnx." : "No ONNX models in the selection."}
              />
            {/if}
          {/if}
        </div>
      {/if}
    </Card>
  </div>
</div>

<style>
  .searchbar :global(.kit-search-input) { flex: 1; min-width: 240px; }
  .layout { display: grid; grid-template-columns: minmax(300px, 420px) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  :global(.results) { max-height: calc(100vh - 190px); overflow: auto; }
  .center { display: flex; justify-content: center; padding: var(--space-5); }
  .hits { list-style: none; margin: var(--space-2) calc(-1 * var(--space-3)) calc(-1 * var(--space-3)); padding: 0; }
  .hit { display: flex; align-items: center; border-top: 1px solid var(--border-muted); }
  .hit.on { background: var(--selected-bg, var(--bg-inset)); box-shadow: inset 3px 0 0 var(--accent-blue); }
  .pick { flex: 1; min-width: 0; text-align: left; background: none; border: 0; padding: var(--space-2) var(--space-3); color: inherit; font: inherit; cursor: pointer; display: flex; flex-direction: column; gap: 4px; }
  .pick:hover { background: var(--bg-surface-hover); }
  .id { font-weight: 500; font-size: var(--font-size-sm); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .sub { display: flex; gap: var(--space-2); align-items: center; font-size: var(--font-size-xs); }
  .stat { display: inline-flex; align-items: center; gap: 3px; }
  .open { padding: var(--space-2) var(--space-3); }
  .title { margin: 0 0 2px; font-size: var(--font-size-lg); overflow-wrap: anywhere; }
  .small { font-size: var(--font-size-sm); }
  .tags { gap: 4px; }
  .files { list-style: none; margin: 0; padding: 0; max-height: 40vh; overflow: auto; }
  .files li { display: flex; align-items: center; gap: var(--space-2); padding: 3px 0; }
  .size { margin-left: auto; font-size: var(--font-size-xs); white-space: nowrap; }
  .hint { font-size: var(--font-size-xs); }
  .totals { text-transform: none; letter-spacing: 0; font-weight: 400; margin-left: var(--space-2); }
</style>
