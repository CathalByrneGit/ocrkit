<script lang="ts">
  import { Button, Card, Chip, CopyValue, Disclosure, EmptyState, IconButton, Notice, Table, TableHeaderCell } from "@kenn-io/kit-ui";
  import { ArrowRight, Check, Download, ExternalLink, Search, Trash2 } from "@lucide/svelte";
  import type { Info, Installed, ModelsResponse } from "./api";
  import { api, mb, packFiles, postJSON, roleName } from "./api";

  interface Props {
    models: ModelsResponse | null;
    info: Info | null;
    /** The model Process will read with. */
    model: string;
    onuse: (id: string) => void;
    onbrowse: () => void;
    onchange: () => void;
  }
  let { models, info, model, onuse, onbrowse, onchange }: Props = $props();

  let pulling = $state<string | null>(null);
  let removing = $state<string | null>(null);
  let error = $state("");
  const hub = $derived(info?.hub_url ?? "https://huggingface.co");
  const packRepo = "monkt/paddleocr-onnx";

  // The pack repository is the packs' cache: only files the user added
  // there on top of the packs count as installed.
  const owned = $derived(packFiles(models));
  const installed = $derived(
    (models?.installed ?? [])
      .map((inst) => ({ ...inst, files: inst.files.filter((f) => !owned.get(inst.repo)?.has(f.path)) }))
      .filter((inst) => inst.files.length),
  );
  const sets = $derived(models?.sets ?? []);

  async function pull(lang: string) {
    pulling = lang;
    error = "";
    try {
      await postJSON("/api/models/pull", { lang });
      onchange();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      pulling = null;
    }
  }

  let dropping = $state<string | null>(null);
  async function dropPack(lang: string) {
    const shared = (models?.packs ?? []).filter((p) => p.Status === "cache").length === 1 ? " and the text detector all packs share" : "";
    if (!confirm(`Remove the ${lang} pack${shared} from this computer? It downloads again the next time you use it.`)) return;
    dropping = lang;
    error = "";
    try {
      await api(`/api/models/pack?lang=${encodeURIComponent(lang)}`, { method: "DELETE" });
      onchange();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      dropping = null;
    }
  }

  async function remove(repo: string) {
    const packs = repo === packRepo ? "\n\nThis repository also holds the downloaded language packs, so they go too; they download again when next used." : "";
    if (!confirm(`Remove ${repo} and its files from this computer?${packs}`)) return;
    removing = repo;
    error = "";
    try {
      await api(`/api/hub/installed?repo=${encodeURIComponent(repo)}`, { method: "DELETE" });
      onchange();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      removing = null;
    }
  }

  const tail = (ref?: string) => (ref ?? "").split("/").pop();
  const size = (inst: Installed) => inst.files.reduce((n, f) => n + f.size, 0);
</script>

<div class="grid">
  <Card level="raised" title="Language packs" meta="PaddleOCR detection + recognition">
    {#if error}<Notice tone="error" variant="inline" message={error} />{/if}
    <p class="muted lead">Each pack reads a family of scripts. A pack downloads the first time you run it, or ahead of time from here, and can be removed again.</p>
    <Table scroll="page">
      {#snippet header()}
        <TableHeaderCell label="Pack" /><TableHeaderCell label="Scripts" fill /><TableHeaderCell label="Size" numeric class="size-col" /><TableHeaderCell label="" />
      {/snippet}
      {#each models?.packs ?? [] as p}
        {@const current = model === p.Name}
        <tr class={[current && "current"]}>
          <td class="name"><strong>{p.Name}</strong>{#if p.Status}<span class="here narrow" title="Downloaded"><Check size={13} aria-label="downloaded" /></span>{/if}</td>
          <td class="muted">{p.Covers}</td>
          <td class="num size-col">
            {#if p.Status}<span class="here" title="Downloaded: {p.Status}"><Check size={13} aria-hidden="true" /> {p.SizeMB.toFixed(0)} MB</span>
            {:else}<span class="muted">{p.SizeMB.toFixed(0)} MB</span>{/if}
          </td>
          <td class="act"><span class="acts">
            <span class="slot">
              {#if p.Status === "cache"}
                <IconButton size="sm" tone="danger" ariaLabel="Remove the downloaded {p.Name} pack" disabled={dropping !== null} onclick={() => dropPack(p.Name)}>
                  {#if dropping === p.Name}<span class="spin" aria-hidden="true"></span>{:else}<Trash2 size={14} />{/if}
                </IconButton>
              {:else if !p.Status}
                <IconButton size="sm" ariaLabel="Download {p.Name} now ({p.SizeMB.toFixed(0)} MB)" disabled={pulling !== null && pulling !== p.Name} onclick={() => pull(p.Name)}>
                  {#if pulling === p.Name}<span class="spin" aria-hidden="true"></span>{:else}<Download size={14} />{/if}
                </IconButton>
              {/if}
            </span>
            {#if current}
              <Chip size="xs" tone="info" uppercase={false} title="Process reads with this pack">in use</Chip>
            {:else}
              <Button size="sm" surface="outline" label="Use" ariaLabel="Use {p.Name} for OCR" onclick={() => onuse(p.Name)} />
            {/if}
          </span></td>
        </tr>
      {/each}
    </Table>
    {#snippet footer()}
      <span class="muted small">From <a class="ext" href="{hub}/{packRepo}" target="_blank" rel="noopener">{packRepo} <ExternalLink size={12} /></a>, checked by SHA-256. Stored in</span>
      {#if models}<CopyValue label="cache directory" value={models.dir} />{/if}
    {/snippet}
  </Card>

  <Card level="raised" title="From Hugging Face" meta={installed.length ? `${installed.length} installed` : ""}>
    {#if !installed.length}
      <EmptyState title="Nothing installed yet" description="Recognition models, detectors and character lists from Hugging Face can stand in for a pack, or for one part of it.">
        <Button size="sm" tone="info" surface="soft" onclick={onbrowse}><Search size={14} /> Search Hugging Face</Button>
      </EmptyState>
    {:else}
      <ul class="repos">
        {#each installed as inst (inst.repo)}
          {@const usable = sets.filter((st) => st.kind === "installed" && st.repo === inst.repo)}
          {@const parts = (models?.choices ?? []).filter((c) => c.repo === inst.repo && inst.files.some((f) => f.path === c.path))}
          <li class="repo">
            <div class="head">
              <div class="title">
                <a class="ext" href="{hub}/{inst.repo}" target="_blank" rel="noopener" title="Open on Hugging Face">{inst.repo} <ExternalLink size={12} /></a>
                <span class="muted small">{inst.files.length} file{inst.files.length === 1 ? "" : "s"} · {mb(size(inst))} · revision <span class="mono">{inst.revision.slice(0, 7)}</span></span>
              </div>
              <IconButton size="sm" tone="danger" ariaLabel="Remove {inst.repo} from this computer" disabled={removing === inst.repo} onclick={() => remove(inst.repo)}>
                <Trash2 size={14} />
              </IconButton>
            </div>

            {#each usable as st (st.id)}
              <div class={["set", !st.compatible && "bad"]}>
                <div class="what">
                  {#if st.compatible}
                    <span>Reads text with <code>{tail(st.rec)}</code></span>
                    <span class="muted small">{st.det_note}{st.dict || st.config ? ` · characters from ${tail(st.dict || st.config)}` : " · characters from the model's metadata"}</span>
                  {:else}
                    <span><code>{tail(st.rec)}</code> can't run yet</span>
                  {/if}
                  {#each st.problems ?? [] as pr}<span class="problem small">{pr}</span>{/each}
                </div>
                {#if model === st.id}
                  <Chip size="xs" tone="info" uppercase={false} title="Process reads with this model">in use</Chip>
                {:else if st.compatible}
                  <Button size="sm" surface="outline" label="Use" ariaLabel="Use {tail(st.rec)} from {inst.repo} for OCR" onclick={() => onuse(st.id)} />
                {/if}
              </div>
            {:else}
              <p class="muted small none">
                {parts.some((c) => c.role) ? "Not a full model on its own: use its parts under Process › Model › Override parts." : "No OCR model found in these files."}
              </p>
            {/each}

            <Disclosure title="Files">
              <ul class="files">
                {#each inst.files as f (f.path)}
                  {@const check = parts.find((c) => c.path === f.path)}
                  <li>
                    <code>{f.path}</code>
                    {#if check && !check.compatible}<span class="problem">needs {check.unsupported?.join(", ")}</span>
                    {:else if check?.role}<span class="muted">{roleName[check.role]}</span>{/if}
                    <span class="muted sz">{mb(f.size)}</span>
                  </li>
                {/each}
              </ul>
            </Disclosure>
          </li>
        {/each}
      </ul>
    {/if}
    {#snippet footer()}
      <Button size="sm" surface="outline" onclick={onbrowse}>Find more on Hugging Face <ArrowRight size={14} /></Button>
    {/snippet}
  </Card>
</div>

<style>
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: var(--space-4); align-items: start; }
  .name { white-space: nowrap; }
  .here.narrow { display: none; margin-left: 4px; vertical-align: -2px; }
  @media (max-width: 560px) { :global(.size-col) { display: none; } .here.narrow { display: inline-flex; } }
  .lead { margin: 0 0 var(--space-3); font-size: var(--font-size-sm); }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .act { white-space: nowrap; text-align: right; }
  .acts { display: inline-flex; align-items: center; justify-content: flex-end; min-height: 28px; }
  .act :global(.kit-chip) { min-width: 46px; justify-content: center; }
  .act :global(.kit-button) { min-width: 46px; }
  .slot { display: inline-flex; width: var(--control-height-sm, 24px); margin-right: var(--space-2); }
  .here { color: var(--accent-green); display: inline-flex; align-items: center; gap: 3px; }
  tr.current td { background: color-mix(in srgb, var(--accent-blue) 7%, transparent); }
  tr.current .name { box-shadow: inset 3px 0 0 var(--accent-blue); }
  .spin { width: 12px; height: 12px; border: 2px solid currentColor; border-right-color: transparent; border-radius: 50%; animation: spin .8s linear infinite; }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) { .spin { animation-duration: 3s; } }
  .small { font-size: var(--font-size-sm); }
  .repos { list-style: none; margin: 0; padding: 0; }
  .repo { padding: var(--space-3) 0; border-top: 1px solid var(--border-muted); display: flex; flex-direction: column; gap: var(--space-2); }
  .repo:first-child { border-top: 0; padding-top: 0; }
  .head { display: flex; align-items: flex-start; gap: var(--space-2); }
  .title { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; }
  .title a { font-weight: 600; overflow-wrap: anywhere; color: var(--text-primary); text-decoration: none; }
  .title a:hover { color: var(--accent-blue); text-decoration: underline; }
  .title a :global(svg) { color: var(--text-muted); }
  .set { display: flex; align-items: center; gap: var(--space-3); padding: var(--space-2) var(--space-3); border-radius: var(--radius-md, 6px); background: var(--bg-inset); }
  .set.bad { background: color-mix(in srgb, var(--accent-red) 8%, transparent); }
  .what { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 2px; font-size: var(--font-size-sm); }
  .problem { color: var(--accent-red); }
  .none { margin: 0; }
  .files { list-style: none; margin: 0; padding: 0; font-size: var(--font-size-sm); }
  .files li { display: flex; gap: var(--space-2); align-items: baseline; padding: 2px 0; }
  .files code { overflow-wrap: anywhere; }
  .sz { margin-left: auto; white-space: nowrap; font-size: var(--font-size-xs); }
  .mono { font-family: var(--font-mono); }
</style>
