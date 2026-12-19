<script lang="ts">
  import { Button, Card, Chip, CopyValue, EmptyState, Notice, Table, TableHeaderCell } from "@kenn-io/kit-ui";
  import { ExternalLink, Download, Trash2 } from "@lucide/svelte";
  import type { Info, ModelsResponse } from "./api";
  import { api, mb, postJSON } from "./api";

  interface Props { models: ModelsResponse | null; info: Info | null; onchange: () => void }
  let { models, info, onchange }: Props = $props();

  let pulling = $state<string | null>(null);
  let removing = $state<string | null>(null);
  let error = $state("");
  const hub = $derived(info?.hub_url ?? "https://huggingface.co");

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

  async function remove(repo: string) {
    const packs = repo === "monkt/paddleocr-onnx" ? "\n\nThis repository holds the downloaded language packs, so they go too." : "";
    if (!confirm(`Remove ${repo} and its files from this computer?${packs}`)) return;
    removing = repo;
    try {
      await api(`/api/hub/installed?repo=${encodeURIComponent(repo)}`, { method: "DELETE" });
      onchange();
    } catch (e) {
      error = (e as Error).message;
    } finally {
      removing = null;
    }
  }
</script>

<div class="grid">
  <Card level="raised" title="OCR language packs" meta="PP-OCRv3 detection · PP-OCRv5 recognition">
    {#if error}<Notice tone="error" variant="inline" message={error} />{/if}
    <Table scroll="page">
      {#snippet header()}
        <TableHeaderCell label="Pack" /><TableHeaderCell label="Scripts" fill /><TableHeaderCell label="Size" numeric /><TableHeaderCell label="" />
      {/snippet}
      {#each models?.packs ?? [] as p}
        <tr>
          <td><strong>{p.Name}</strong></td>
          <td class="muted">{p.Covers}</td>
          <td class="num">{p.SizeMB.toFixed(0)} MB</td>
          <td class="act">
            {#if p.Status}
              <span class="ready-cell"><Chip size="xs" tone="success" dot uppercase={false} title={p.Status}>ready</Chip></span>
            {:else}
              <Button size="sm" busy={pulling === p.Name} disabled={pulling !== null} onclick={() => pull(p.Name)}><Download size={14} /> Download</Button>
            {/if}
          </td>
        </tr>
      {/each}
    </Table>
    {#snippet footer()}
      <span class="muted small">Models from <a class="ext" href="{hub}/monkt/paddleocr-onnx" target="_blank" rel="noopener">monkt/paddleocr-onnx <ExternalLink size={12} /></a>, checked by SHA-256. Cache: </span>
      {#if models}<CopyValue label="cache directory" value={models.dir} />{/if}
    {/snippet}
  </Card>

  <Card level="raised" title="Installed from Hugging Face" meta="choose them under Process › Model">
    {#if !models?.installed?.length}
      <EmptyState title="Nothing installed yet" description="Search the Hugging Face tab for ONNX models and install them here." />
    {:else}
      <div class="stack">
        {#each models.installed as inst}
          {@const live = (models?.choices ?? []).filter((c) => c.repo === inst.repo && c.path.endsWith(".onnx"))}
          {@const ok = live.filter((c) => c.compatible).length}
          {@const total = live.length}
          {@const usable = (models?.sets ?? []).filter((st) => st.kind !== "pack" && st.repo === inst.repo)}
          <Card level="inset" padding="sm">
            <div class="row">
              <a class="ext repo" href="{hub}/{inst.repo}" target="_blank" rel="noopener">{inst.repo} <ExternalLink size={13} /></a>
              <span class="muted mono">@{inst.revision.slice(0, 7)}</span>
              <span class="spacer"></span>
              {#if total}
                <Chip size="xs" tone={ok === total ? "success" : "warning"} uppercase={false}>{ok}/{total} run on goonnx</Chip>
              {/if}
              <Button size="sm" tone="danger" surface="soft" busy={removing === inst.repo} onclick={() => remove(inst.repo)} title="Remove {inst.repo}"><Trash2 size={14} /> Remove</Button>
            </div>
            {#each usable as st}
              <p class="usable">
                <Chip size="xs" tone={st.compatible ? "success" : "danger"} uppercase={false}>{st.compatible ? "OCR model" : "unsupported"}</Chip>
                <code>{st.rec.split("/").slice(3).join("/")}</code>
                <span class="muted">· {st.det_note}{st.dict || st.config ? ` · characters: ${(st.dict || st.config || "").split("/").pop()}` : ""}</span>
              </p>
              {#each st.problems ?? [] as pr}<p class="usable bad">{pr}</p>{/each}
            {/each}
            <ul class="files">
              {#each inst.files as f}
                {@const check = models?.choices?.find((c) => c.repo === inst.repo && c.path === f.path)}
                {@const role = check?.role}
                <li>
                  <code>{f.path}</code> <span class="muted">{mb(f.size)}</span>
                  {#if role}<Chip size="xs" tone="neutral" uppercase={false} title="Can replace the {role} part under Process › Model › Override parts">{role}</Chip>{/if}
                  {#if check && !check.compatible}<span class="bad">unsupported: {check.unsupported?.join(", ")}</span>{/if}
                </li>
              {/each}
            </ul>
          </Card>
        {/each}
      </div>
    {/if}
  </Card>
</div>

<style>
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: var(--space-4); align-items: start; }
  .num { text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }
  .act { text-align: right; white-space: nowrap; }
  .ready-cell { display: inline-flex; align-items: center; min-height: 28px; }
  .repo { font-weight: 600; }
  .small { font-size: var(--font-size-sm); }
  .files { margin: var(--space-2) 0 0; padding-left: var(--space-4); font-size: var(--font-size-sm); }
  .files li { margin: 2px 0; }
  .usable { margin: var(--space-2) 0 0; font-size: var(--font-size-sm); display: flex; gap: 6px; align-items: center; flex-wrap: wrap; }
  .bad { color: var(--accent-red); font-size: var(--font-size-xs); margin-left: 6px; }
</style>
