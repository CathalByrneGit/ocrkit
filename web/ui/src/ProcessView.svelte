<script lang="ts">
  import {
    Button, Card, Chip, CodeBlock, CopyButton, Disclosure, EmptyState, Markdown,
    Notice, SegmentedControl, Tabs, Table, TableHeaderCell,
  } from "@kenn-io/kit-ui";
  import { FileUp, Download, ScanText, LocateFixed } from "@lucide/svelte";
  import type { Info, ModelsResponse, ProcessResult, Rect, Settings } from "./api";
  import { api, confTone } from "./api";
  import AdvancedSettings from "./AdvancedSettings.svelte";
  import ModelPicker from "./ModelPicker.svelte";
  import SchemaBuilder from "./SchemaBuilder.svelte";
  import Citation from "./Citation.svelte";
  import { checkSchema, flattenObjects } from "./schema";

  interface Props { info: Info | null; models: ModelsResponse | null; onmodels: () => void }
  let { info, models, onmodels }: Props = $props();

  let file = $state<File | null>(null);
  let model = $state("english");
  let det = $state("");
  let rec = $state("");
  let dict = $state("");
  let settings = $state<Settings | null>(null);
  let focus = $state<{ page: number; box: Rect; label: string } | null>(null);
  let reviewOnly = $state(false);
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

  // Settings start from the server's defaults once /api/info arrives.
  $effect(() => {
    if (info && !settings) settings = { ...info.settings };
  });
  const reviewBelow = $derived(result?.settings.review_below ?? settings?.review_below ?? 0.8);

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
  // nested objects flatten to dotted rows (bill_to.email); arrays stay whole
  const fields = $derived(flattenObjects(result?.extraction.fields ?? {}));
  const needsReview = $derived(fields.filter(([k]) => result?.extraction.sources?.[k]?.review).map(([k]) => k));
  const shownFields = $derived(reviewOnly ? fields.filter(([k]) => needsReview.includes(k)) : fields);

  function locate(name: string) {
    const src = result?.extraction.sources?.[name];
    if (!src?.bbox || !src.page) return;
    page = src.page - 1;
    focus = { page: page, box: src.bbox, label: name };
    document.querySelector(".preview")?.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function pick(f: File | undefined | null) {
    if (!f) return;
    file = f;
    run();
  }

  async function run() {
    if (!file) return;
    const sc = checkSchema(schema);
    if (!sc.ok) {
      error = `Extraction schema: ${sc.message}`;
      return;
    }
    busy = true;
    error = "";
    const fd = new FormData();
    fd.append("file", file);
    fd.append("model", model);
    if (det) fd.append("det", det);
    if (rec) fd.append("rec", rec);
    if (dict) fd.append("dict", dict);
    if (settings) fd.append("settings", JSON.stringify(settings));
    if (schema.trim()) fd.append("schema", schema);
    if (mdy) fd.append("mdy", "1");
    try {
      result = await api<ProcessResult>("/api/process", { method: "POST", body: fd });
      page = 0;
      focus = null;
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
    if (Array.isArray(v)) {
      if (v.every((x) => x === null || typeof x !== "object")) return v.map((x) => String(x ?? "—")).join(", ");
      return `${v.length} row(s)`;
    }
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

        <ModelPicker {models} bind:model bind:det bind:rec bind:dict info={result?.model_info} />
        <SchemaBuilder bind:schema suggestion={result?.suggested_schema ?? ""} />
        {#if settings && info}
          <AdvancedSettings bind:settings bind:mdy defaults={info.settings} presets={info.presets} choices={info.adapter_choices} />
        {/if}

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
                  class={[hover === i && "on", l.confidence < reviewBelow && "low"]}
                  onmouseenter={() => (hover = i)}
                  onmouseleave={() => (hover = null)}
                ><title>{l.text} ({(l.confidence * 100).toFixed(0)}%)</title></rect>
              {/each}
              {#if focus && focus.page === page}
                {@const b = focus.box}
                <rect class="focus" x={b.x0 - 4} y={b.y0 - 4} width={b.x1 - b.x0 + 8} height={b.y1 - b.y0 + 8} rx="4"><title>{focus.label}</title></rect>
              {/if}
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
              <div class="row">
                <h3 class="section-title">Fields</h3>
                <span class="spacer"></span>
                {#if needsReview.length}
                  <Chip size="sm" tone="warning" uppercase={false}>{needsReview.length} to review</Chip>
                  <SegmentedControl ariaLabel="Show fields" value={reviewOnly ? "review" : "all"} onchange={(v) => (reviewOnly = v === "review")}
                    options={[{ value: "all", label: "All" }, { value: "review", label: "Needs review" }]} />
                {:else}
                  <Chip size="sm" tone="success" uppercase={false}>all above {Math.round(reviewBelow * 100)}%</Chip>
                {/if}
              </div>
              <Table scroll="page">
                {#snippet header()}
                  <TableHeaderCell label="Field" /><TableHeaderCell label="Value" fill /><TableHeaderCell label="Source" /><TableHeaderCell label="Confidence" /><TableHeaderCell label="" />
                {/snippet}
                {#each shownFields as [k, v]}
                  {@const src = result.extraction.sources?.[k]}
                  <tr class={[focus?.label === k && "focused"]}>
                    <td class="mono">{#if k.includes(".")}<span class="muted">{k.slice(0, k.lastIndexOf(".") + 1)}</span>{k.slice(k.lastIndexOf(".") + 1)}{:else}{k}{/if}</td>
                    <td>
                      {fmtValue(v)}
                      {#if src?.bbox && src.page && result.pages[src.page - 1]}
                        <Citation page={result.pages[src.page - 1]} box={src.bbox} height={src.method === "table" ? 64 : 24} maxWidth={src.method === "table" ? 320 : 240} />
                      {:else if src?.line && src.line !== src.raw}<div class="cite" title="OCR line">“{src.line}”</div>{/if}
                    </td>
                    <td>
                      {#if src && src.method !== "missing"}
                        <Chip size="xs" tone="info" uppercase={false} title={src.raw ? `raw: ${src.raw}` : undefined}>{src.method.replace("_", " ")}{src.page ? ` · p${src.page}` : ""}</Chip>
                      {:else}<Chip size="xs" tone="danger" uppercase={false}>not found</Chip>{/if}
                    </td>
                    <td class="conf">
                      {#if src && src.method !== "missing"}
                        <Chip size="xs" tone={confTone(src.confidence, reviewBelow)} uppercase={false} title={src.review ? "below the review threshold" : undefined}>
                          {Math.round(src.confidence * 100)}%{src.review ? " · review" : ""}
                        </Chip>
                      {/if}
                    </td>
                    <td>
                      {#if src?.bbox}
                        <button type="button" class="loc" onclick={() => locate(k)} title="Show where {k} was read" aria-label="Show where {k} was read"><LocateFixed size={14} /></button>
                      {/if}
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
  .drop {
    display: flex; flex-direction: column; align-items: center; gap: 6px; padding: var(--space-5) var(--space-3);
    border: 1.5px dashed var(--border-default); border-radius: var(--radius-lg); background: var(--bg-inset);
    color: var(--text-primary); font: inherit; cursor: pointer; text-align: center;
  }
  .drop:hover, .drop.drag { border-color: var(--accent-blue); color: var(--accent-blue); }
  .drop .muted { font-size: var(--font-size-xs); }
  .preview { position: relative; line-height: 0; }
  .preview img { width: 100%; border-radius: var(--radius-sm); }
  .preview svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .preview rect { fill: color-mix(in srgb, var(--accent-blue) 8%, transparent); stroke: var(--accent-blue); stroke-width: 1.5; vector-effect: non-scaling-stroke; }
  .preview rect.low { stroke: var(--accent-amber); fill: color-mix(in srgb, var(--accent-amber) 10%, transparent); }
  .preview rect.focus { fill: color-mix(in srgb, var(--accent-purple) 6%, transparent); stroke: var(--accent-purple); stroke-width: 3; animation: pulse 1.2s ease-out 2; }
  @keyframes pulse { 0% { stroke-width: 6; } 100% { stroke-width: 3; } }
  .cite { font-size: var(--font-size-xs); color: var(--text-muted); font-style: italic; margin-top: 2px; }
  .conf { white-space: nowrap; }
  .loc { background: none; border: 0; color: var(--accent-blue); cursor: pointer; padding: 2px; display: inline-flex; border-radius: var(--radius-sm); }
  .loc:hover { background: var(--bg-surface-hover); }
  tr.focused td { background: color-mix(in srgb, var(--accent-purple) 8%, transparent); }
  .preview rect.on { fill: color-mix(in srgb, var(--accent-blue) 28%, transparent); stroke-width: 2.5; }
  .hovered { margin: var(--space-2) 0 0; font-size: var(--font-size-sm); }
  :global(.output) { min-height: 70vh; overflow: hidden; }
  .toolbar { display: flex; align-items: center; gap: var(--space-2); padding: 0 var(--space-3); border-bottom: 1px solid var(--border-muted); flex-wrap: wrap; }
  .body { padding: var(--space-3); }
  .md { padding: var(--space-2) var(--space-4); }
  .pad { padding: var(--space-1); }
  .body :global(.code) { margin: 0; }
</style>
