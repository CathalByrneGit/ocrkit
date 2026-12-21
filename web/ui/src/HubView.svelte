<script lang="ts">
  import { Button, Card, Checkbox, Chip, EmptyState, Notice, SearchInput, Spinner } from "@kenn-io/kit-ui";
  import { ExternalLink, Download, Heart, HardDrive, Check } from "@lucide/svelte";
  import type { HubModel, Info, Installed, ModelsResponse, RepoFiles } from "./api";
  import { api, catalogueFiles, compact, fileRole, mb, postJSON, roleName } from "./api";

  interface Props {
    info: Info | null;
    models: ModelsResponse | null;
    onuse: (id: string) => void;
    onmodels: () => void;
    oninstalled: () => void;
  }
  let { info, models, onuse, onmodels, oninstalled }: Props = $props();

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

  // Repos installed from search (catalogue files don't count).
  const have = $derived.by(() => {
    const own = catalogueFiles(models);
    return new Map((models?.others ?? []).filter((i) => i.files.some((f) => !own.get(i.repo)?.has(f.path))).map((i) => [i.repo, i]));
  });
  const mine = $derived(selected ? have.get(selected.id) : undefined);
  const usable = $derived(selected ? (models?.sets ?? []).filter((s) => s.kind === "installed" && s.repo === selected!.id && s.compatible) : []);
  const plural = (n: number, w: string) => `${n} ${w}${n === 1 ? "" : "s"}`;

  async function search(opts: { pick?: boolean } = {}) {
    searching = true;
    error = "";
    try {
      hits = await api<HubModel[]>(`/api/hub/search?q=${encodeURIComponent(query)}${all ? "&all=1" : ""}`);
      if (opts.pick === false) return;
      if (hits[0]) select(hits[0]);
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
    if (hits === null) search({ pick: false });
  });
</script>

<div class="stack">
  <div class="row searchbar">
    <SearchInput bind:value={query} placeholder="Search ONNX models: paddleocr, layout, table, ocr…" block
      onkeydown={(e) => e.key === "Enter" && search()} ariaLabel="Search Hugging Face" />
    <Checkbox bind:checked={all} label="Include repos not tagged ONNX" />
    <Button tone="info" surface="solid" busy={searching} busyLabel="Searching" label="Search" onclick={() => search()} />
  </div>
  <p class="muted small unreviewed">Results are not reviewed: they may not run, or read well. Reviewed models are on the <button type="button" class="linkish" onclick={onmodels}>Models page</button>.</p>
  {#if error}<Notice tone="error" message={error} />{/if}

  <div class={["layout", hits?.length === 0 && "single"]}>
    <Card level="raised" padding="sm" class="results">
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
                  {#if have.has(m.id)}<span class="mark" title="Installed on this computer"><Check size={12} aria-hidden="true" /> installed</span>{/if}
                  {#if likelyUnsupported(m)}<Chip size="xs" tone="warning" uppercase={false} title="Encoder-decoder and vision-language models don't run on goonnx yet">likely unsupported</Chip>
                  {:else if m.pipeline_tag}<Chip size="xs" tone="muted" uppercase={false}>{m.pipeline_tag}</Chip>{/if}
                  <span class="muted stat"><Download size={11} /> {compact(m.downloads)}</span>
                  <span class="muted stat"><Heart size={11} /> {m.likes}</span>
                  {#if m.used_storage}<span class="muted stat" title="Storage on Hugging Face (all files and revisions)"><HardDrive size={11} /> {mb(m.used_storage)}</span>{/if}
                </span>
              </button>
            </li>
          {/each}
        </ul>
      {/if}
    </Card>

    {#if hits?.length !== 0}
    <Card level="raised" class="detail">
      {#if !selected}
        <EmptyState title="Search Hugging Face for ONNX OCR models." description="Pick a result to see its files, then install the ones you want." />
      {:else}
        <div class="stack">
          <div>
            <h2 class="title">{selected.id}</h2>
            <span class="muted small">{#if selected.downloads >= 0}{selected.downloads.toLocaleString()} downloads · {selected.likes} likes · updated {new Date(selected.lastModified).toLocaleDateString()} ·{/if}
              <a class="ext" href={selected.url} target="_blank" rel="noopener">Open on Hugging Face <ExternalLink size={12} /></a></span>
          </div>
          {#if mine && !installed}
            <div class="have">
              <Check size={15} aria-hidden="true" />
              <span>Installed{files && files.revision !== mine.revision ? "; Hugging Face has a newer revision" : ""}.</span>
              <span class="spacer"></span>
              {#if usable[0]}<Button size="sm" surface="outline" label="Use for OCR" onclick={() => onuse(usable[0].id)} />{/if}
              <Button size="sm" surface="outline" label="See under Models" onclick={onmodels} />
            </div>
          {/if}
          {#if likelyUnsupported(selected)}
            <Notice tone="warning" variant="inline" message="This looks like an encoder-decoder or vision-language model. ocrkit runs detector + CTC recogniser pairs, so it probably won't read with this one." />
          {/if}
          {#if selected.pipeline_tag || selected.tags?.length}
            <div class="row tags">
              {#if selected.pipeline_tag}<Chip size="xs" tone="info" uppercase={false}>{selected.pipeline_tag}</Chip>{/if}
              {#each (selected.tags ?? []).filter((t) => !t.includes(":") && t !== selected?.pipeline_tag).slice(0, 14) as t}<Chip size="xs" tone="neutral" uppercase={false}>{t}</Chip>{/each}
            </div>
          {/if}

          <h3 class="files-head">Files
            {#if files}<span class="muted totals">{plural(files.files.length, "file")} · {mb(totalSize)}{onnxCount ? ` · ${onnxCount} ONNX (${mb(onnxSize)})` : ""}</span>{/if}</h3>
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
                  {#if fileRole(f.path)}<span class="muted role">{roleName[fileRole(f.path) as "det"]}</span>{/if}
                  <span class="muted size">{mb(f.size)}</span>
                </li>
              {/each}
            </ul>
            <div class="row">
              <Button tone="info" surface="solid" busy={installing} busyLabel="Downloading {mb(pickedSize)}" disabled={!picked.length} onclick={install}
                label={picked.length ? `${mine ? "Install again" : "Install"}: ${plural(picked.length, "file")}, ${mb(pickedSize)}` : "Pick files to install"} />
              <span class="muted hint">{installing ? `Downloading ${mb(pickedSize)}; large models take a while.` : "Each .onnx file is checked to see whether it runs on goonnx."}</span>
            </div>
            {#if installError}<Notice tone="error" variant="inline" message={installError} />{/if}
            {#if installed}
              {@const bad = (installed.models ?? []).filter((m) => !m.compatible)}
              <Notice
                tone={bad.length ? "warning" : "success"}
                title="Installed {plural(installed.files.length, "file")}"
                message={bad.length
                  ? `${plural(bad.length, "model")} use${bad.length === 1 ? "s" : ""} operators goonnx doesn't support yet: ${[...new Set(bad.flatMap((m) => m.unsupported ?? []))].join(", ")}`
                  : usable.length ? "It runs on goonnx and is ready to read with." : (installed.models ?? []).length ? "It runs on goonnx. Use its parts under Process › Model › Override parts." : "No ONNX models in the selection."}
                actionLabel={usable[0] ? "Use for OCR" : "See under Models"}
                onaction={() => (usable[0] ? onuse(usable[0].id) : onmodels())}
              />
            {/if}
          {/if}
        </div>
      {/if}
    </Card>
    {/if}
  </div>
</div>

<style>
  .unreviewed { margin: calc(-1 * var(--space-1)) 0 0; }
  .linkish { background: none; border: 0; padding: 0; color: var(--accent-blue); cursor: pointer; font: inherit; text-decoration: underline; }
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
  .layout.single { grid-template-columns: minmax(0, 520px); }
  .mark { display: inline-flex; align-items: center; gap: 3px; color: var(--accent-green); font-size: var(--font-size-xs); }
  .have { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; padding: var(--space-2) var(--space-3); border-radius: var(--radius-md, 6px);
    background: color-mix(in srgb, var(--accent-green) 9%, transparent); color: var(--text-primary); font-size: var(--font-size-sm); }
  .have :global(svg) { color: var(--accent-green); }
  .spacer { flex: 1; }
  .files-head { margin: 0; font-size: var(--font-size-md, 14px); font-weight: 600; }
  .role { font-size: var(--font-size-xs); white-space: nowrap; }
  .title { margin: 0 0 2px; font-size: var(--font-size-lg); overflow-wrap: anywhere; }
  .small { font-size: var(--font-size-sm); }
  .tags { gap: 4px; }
  .files { list-style: none; margin: 0; padding: 0; max-height: 40vh; overflow: auto; }
  .files li { display: flex; align-items: center; gap: var(--space-2); padding: 3px 0; }
  .size { margin-left: auto; font-size: var(--font-size-xs); white-space: nowrap; }
  .hint { font-size: var(--font-size-xs); }
  .totals { font-weight: 400; font-size: var(--font-size-sm); margin-left: var(--space-2); }
</style>
