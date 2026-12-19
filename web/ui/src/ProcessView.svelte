<script lang="ts">
  import {
    Button, Card, Checkbox, Chip, CodeBlock, CopyButton, Disclosure, EmptyState, Markdown,
    Notice, SegmentedControl, SelectDropdown, Tabs, Table, TableHeaderCell,
  } from "@kenn-io/kit-ui";
  import { FileUp, Download, ScanText } from "@lucide/svelte";
  import type { Info, ModelsResponse, ProcessResult } from "./api";
  import { api } from "./api";

  interface Props { info: Info | null; models: ModelsResponse | null; onmodels: () => void }
  let { info, models, onmodels }: Props = $props();

  let file = $state<File | null>(null);
  let lang = $state("english");
  let schema = $state("");
  let mdy = $state(false);
  let busy = $state(false);
  let error = $state("");
  let result = $state<ProcessResult | null>(null);
  let page = $state(0);
  let format = $state("markdown");
  let raw = $state(false);
  let csvKind = $state("tables");
  let dragging = $state(false);
  let hover = $state<number | null>(null);
  let input: HTMLInputElement;

  const formats = [
    { id: "markdown", label: "Markdown" },
    { id: "text", label: "Text" },
    { id: "json", label: "JSON" },
    { id: "extract", label: "Extract" },
    { id: "csv", label: "CSV" },
  ];

  const langOptions = $derived(
    (models?.packs ?? []).map((p) => ({
      value: p.Name,
      label: p.Status ? p.Name : `${p.Name} — downloads ${p.SizeMB.toFixed(0)} MB`,
      triggerLabel: p.Name,
      indicator: p.Status ? { tone: "success" as const, title: "downloaded" } : undefined,
    })),
  );

  const output = $derived.by(() => {
    if (!result) return "";
    switch (format) {
      case "markdown": return result.markdown;
      case "text": return result.text;
      case "json": return result.json;
      case "extract": return JSON.stringify(result.extraction, null, 2);
      default: return result.csv[csvKind] ?? "";
    }
  });

  const fileName = $derived.by(() => {
    const base = (result?.name ?? "document").replace(/\.[^.]+$/, "");
    const ext: Record<string, string> = { markdown: "md", text: "txt", json: "json", extract: "extract.json" };
    return format === "csv" ? `${base}.${csvKind}.csv` : `${base}.${ext[format]}`;
  });

  const lineCount = $derived(result?.pages.reduce((n, p) => n + (p.lines?.length ?? 0), 0) ?? 0);
  const fields = $derived(Object.entries(result?.extraction.fields ?? {}));

  function pick(f: File | undefined | null) {
    if (!f) return;
    file = f;
    run();
  }

  async function run() {
    if (!file) return;
    busy = true;
    error = "";
    const fd = new FormData();
    fd.append("file", file);
    fd.append("lang", lang);
    if (schema.trim()) fd.append("schema", schema);
    if (mdy) fd.append("mdy", "1");
    try {
      result = await api<ProcessResult>("/api/process", { method: "POST", body: fd });
      page = 0;
      if (schema.trim()) format = "extract";
      onmodels(); // a first run may have downloaded a language pack
    } catch (e) {
      error = (e as Error).message;
    } finally {
      busy = false;
    }
  }

  function download() {
    const type = format === "csv" ? "text/csv" : format === "markdown" ? "text/markdown" : format.includes("json") || format === "extract" ? "application/json" : "text/plain";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([output], { type }));
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function fmtValue(v: unknown): string {
    if (v === null || v === undefined) return "—";
    if (Array.isArray(v)) return `${v.length} row(s)`;
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }
</script>

<div class="layout">
  <div class="stack side">
    <Card level="raised" title="Document">
      <div class="stack">
        <button
          type="button"
          class={["drop", dragging && "drag"]}
          onclick={() => input.click()}
          ondragover={(e) => { e.preventDefault(); dragging = true; }}
          ondragleave={() => (dragging = false)}
          ondrop={(e) => { e.preventDefault(); dragging = false; pick(e.dataTransfer?.files[0]); }}
        >
          <FileUp size={22} />
          {#if file}
            <strong>{file.name}</strong>
            <span class="muted">{(file.size / 1e6).toFixed(2)} MB · click or drop to replace</span>
          {:else}
            <strong>Drop an image or PDF</strong>
            <span class="muted">PNG, JPEG, TIFF, BMP, WebP{info?.pdf ? ", PDF" : ""}</span>
          {/if}
        </button>
        <input bind:this={input} type="file" hidden accept="image/*,.pdf" onchange={(e) => pick(e.currentTarget.files?.[0])} />

        <div class="row">
          <span class="muted label">Language</span>
          <SelectDropdown value={lang} options={langOptions} onchange={(v) => (lang = v)} title="OCR language pack" />
          <span class="spacer"></span>
          <Checkbox bind:checked={mdy} label="US dates" />
        </div>

        <Disclosure title="Extraction schema" open={!!schema}>
          <textarea
            class="schema"
            bind:value={schema}
            spellcheck="false"
            placeholder={'{"invoice_number": "string", "date": "date", "total": "money"}'}
          ></textarea>
          <p class="muted hint">A field map, <code>{'{"fields": {…}}'}</code> or a JSON Schema. Leave empty for key/values and entities only.</p>
        </Disclosure>

        <Button tone="info" surface="solid" busy={busy} busyLabel="Running OCR" disabled={!file} onclick={run}>
          <ScanText size={16} /> Run OCR
        </Button>
        {#if error}<Notice tone="error" variant="inline" message={error} />{/if}
      </div>
    </Card>

    {#if result}
      {@const p = result.pages[page]}
      {#if p}
        <Card level="default" padding="sm" title="Preview" meta={`${result.pages.length} page${result.pages.length === 1 ? "" : "s"} · ${lineCount} lines · ${(result.elapsed_ms / 1000).toFixed(2)} s`}>
          {#snippet actions()}
            {#if result && result.pages.length > 1}
              <SegmentedControl
                ariaLabel="Page"
                value={String(page)}
                options={result.pages.map((_, i) => ({ value: String(i), label: String(i + 1) }))}
                onchange={(v) => (page = Number(v))}
              />
            {/if}
          {/snippet}
          <div class="preview">
            <img src={p.preview} alt="Page {page + 1}" />
            <svg viewBox="0 0 {p.width} {p.height}" preserveAspectRatio="none">
              {#each p.lines ?? [] as l, i}
                <rect
                  role="presentation"
                  x={l.bbox.x0} y={l.bbox.y0} width={l.bbox.x1 - l.bbox.x0} height={l.bbox.y1 - l.bbox.y0}
                  class={[hover === i && "on"]}
                  onmouseenter={() => (hover = i)}
                  onmouseleave={() => (hover = null)}
                ><title>{l.text} ({(l.confidence * 100).toFixed(0)}%)</title></rect>
              {/each}
            </svg>
          </div>
          {#if hover !== null && p.lines[hover]}
            <p class="hovered mono">{p.lines[hover].text} <span class="muted">{(p.lines[hover].confidence * 100).toFixed(0)}%</span></p>
          {/if}
        </Card>
      {/if}
    {/if}
  </div>

  <Card level="raised" padding="none" class="output">
    {#if !result}
      <EmptyState
        title={busy ? "Running OCR…" : "No document yet"}
        description="Results appear here as Markdown, plain text, JSON, extracted fields and CSV."
        align="center"
      />
    {:else}
      <div class="toolbar">
        <Tabs tabs={formats} bind:value={format} ariaLabel="Output format" />
        <span class="spacer"></span>
        {#if format === "markdown"}
          <SegmentedControl ariaLabel="Markdown view" value={raw ? "raw" : "rendered"} onchange={(v) => (raw = v === "raw")}
            options={[{ value: "rendered", label: "Rendered" }, { value: "raw", label: "Source" }]} />
        {:else if format === "csv"}
          <SegmentedControl ariaLabel="CSV content" value={csvKind} onchange={(v) => (csvKind = v)}
            options={(info?.csv_kinds ?? Object.keys(result.csv)).map((k) => ({ value: k, label: k }))} />
        {/if}
        <CopyButton text={output} title="Copy {fileName}" />
        <Button size="sm" surface="outline" onclick={download} title="Download {fileName}"><Download size={14} /> {fileName}</Button>
      </div>
      <div class="body">
        {#if format === "markdown" && !raw}
          <div class="md"><Markdown source={result.markdown} /></div>
        {:else if format === "extract"}
          <div class="stack pad">
            {#if fields.length}
              <h3 class="section-title">Fields</h3>
              <Table scroll="page">
                {#snippet header()}
                  <TableHeaderCell label="Field" /><TableHeaderCell label="Value" fill /><TableHeaderCell label="Found by" />
                {/snippet}
                {#each fields as [k, v]}
                  <tr>
                    <td class="mono">{k}</td>
                    <td>{fmtValue(v)}</td>
                    <td>
                      {#if result.extraction.sources?.[k]}
                        <Chip size="xs" tone="info" uppercase={false}>{result.extraction.sources[k].method.replace("_", " ")}</Chip>
                      {:else}<Chip size="xs" tone="warning" uppercase={false}>not found</Chip>{/if}
                    </td>
                  </tr>
                {/each}
              </Table>
            {/if}
            {#if result.extraction.key_values?.length}
              <h3 class="section-title">Key / values</h3>
              <Table scroll="page">
                {#snippet header()}<TableHeaderCell label="Key" /><TableHeaderCell label="Value" fill />{/snippet}
                {#each result.extraction.key_values as kv}<tr><td>{kv.key}</td><td>{kv.value}</td></tr>{/each}
              </Table>
            {/if}
            {#if result.extraction.entities?.length}
              <h3 class="section-title">Entities</h3>
              <div class="row">
                {#each result.extraction.entities as e}
                  <Chip size="sm" tone="neutral" uppercase={false} title={e.normalized !== undefined ? `normalized: ${JSON.stringify(e.normalized)}` : undefined}>
                    <span class="muted">{e.type}</span>&nbsp;{e.text}
                  </Chip>
                {/each}
              </div>
            {/if}
            <Disclosure title="Raw JSON"><CodeBlock code={output} language="json" maxHeight="480px" /></Disclosure>
          </div>
        {:else}
          <CodeBlock
            code={output}
            language={format === "json" ? "json" : format === "markdown" ? "markdown" : undefined}
            title={fileName}
            wrap={format !== "csv"}
            copyable={false}
            lineNumbers={format === "csv"}
            class="code"
          />
        {/if}
      </div>
    {/if}
  </Card>
</div>

<style>
  .layout { display: grid; grid-template-columns: minmax(320px, 420px) minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }
  .side { position: sticky; top: var(--space-4); }
  .label { font-size: var(--font-size-sm); }
  .drop {
    display: flex; flex-direction: column; align-items: center; gap: 6px; padding: var(--space-5) var(--space-3);
    border: 1.5px dashed var(--border-default); border-radius: var(--radius-lg); background: var(--bg-inset);
    color: var(--text-primary); font: inherit; cursor: pointer; text-align: center;
  }
  .drop:hover, .drop.drag { border-color: var(--accent-blue); color: var(--accent-blue); }
  .drop .muted { font-size: var(--font-size-xs); }
  .schema {
    width: 100%; box-sizing: border-box; min-height: 120px; resize: vertical; font-family: var(--font-mono); font-size: var(--font-size-xs);
    background: var(--bg-inset); color: var(--text-primary); border: 1px solid var(--border-control, var(--border-default));
    border-radius: var(--radius-md); padding: var(--space-2);
  }
  .hint { font-size: var(--font-size-xs); margin: 4px 0 0; }
  .preview { position: relative; line-height: 0; }
  .preview img { width: 100%; border-radius: var(--radius-sm); }
  .preview svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .preview rect { fill: color-mix(in srgb, var(--accent-blue) 8%, transparent); stroke: var(--accent-blue); stroke-width: 1.5; vector-effect: non-scaling-stroke; }
  .preview rect.on { fill: color-mix(in srgb, var(--accent-blue) 28%, transparent); stroke-width: 2.5; }
  .hovered { margin: var(--space-2) 0 0; font-size: var(--font-size-sm); }
  :global(.output) { min-height: 70vh; overflow: hidden; }
  .toolbar { display: flex; align-items: center; gap: var(--space-2); padding: 0 var(--space-3); border-bottom: 1px solid var(--border-muted); flex-wrap: wrap; }
  .body { padding: var(--space-3); }
  .md { padding: var(--space-2) var(--space-4); }
  .pad { padding: var(--space-1); }
  .body :global(.code) { margin: 0; }
</style>
