<script lang="ts">
  import {
    Button, Card, Chip, CodeBlock, CopyButton, Disclosure, EmptyState, IconButton, Markdown,
    Notice, SegmentedControl, Tabs, Table, TableHeaderCell,
  } from "@kenn-io/kit-ui";
  import { FileUp, Download, ScanText, LocateFixed, RotateCcw } from "@lucide/svelte";
  import { onMount } from "svelte";
  import type { Info, ModelsResponse, ProcessResult, Rect, Settings } from "./api";
  import { api, confTone, mb } from "./api";
  import AdvancedSettings from "./AdvancedSettings.svelte";
  import ModelPicker from "./ModelPicker.svelte";
  import SchemaBuilder from "./SchemaBuilder.svelte";
  import Citation from "./Citation.svelte";
  import { checkSchema, flattenObjects, hasValue, parseSchema, schemaPaths } from "./schema";

  interface Props { info: Info | null; models: ModelsResponse | null; model: string; onmodels: () => void }
  let { info, models, model = $bindable(), onmodels }: Props = $props();

  let file = $state<File | null>(null);
  let det = $state("");
  let rec = $state("");
  let dict = $state("");
  let settings = $state<Settings | null>(null);
  // pinned: set by the locate button. peek: follows the pointer over a field row.
  let focus = $state<{ page: number; box: Rect; label: string } | null>(null);
  let peek = $state<string | null>(null);
  let reviewOnly = $state(false);
  let schema = $state("");
  let mdy = $state(false);
  let busy = $state(false);
  let error = $state("");
  let result = $state<ProcessResult | null>(null);
  let lastRun = $state("");
  let page = $state(0);
  let format = $state("markdown");
  let raw = $state(false);
  let csvKind = $state("tables");
  let dragging = $state(false);
  let hover = $state<number | null>(null);
  let wide = $state(false);
  let input: HTMLInputElement;
  let rail = $state<HTMLElement>();

  const formats = [
    { id: "markdown", label: "Markdown" },
    { id: "text", label: "Text" },
    { id: "json", label: "JSON" },
    { id: "extract", label: "Fields" },
    { id: "csv", label: "CSV" },
  ];
  const csvLabels: Record<string, string> = { tables: "Tables", lines: "Lines", kv: "Key/values", entities: "Entities", fields: "Fields" };

  // At 1360 px and up the page gets its own column; below that it sits at the
  // foot of the scrolling rail.
  onMount(() => {
    const mq = matchMedia("(min-width: 1360px)");
    const set = () => (wide = mq.matches);
    set();
    mq.addEventListener("change", set);
    return () => mq.removeEventListener("change", set);
  });

  // Settings start from the server's defaults once /api/info arrives.
  $effect(() => {
    if (info && !settings) settings = { ...info.settings };
  });
  const reviewBelow = $derived(result?.settings.review_below ?? settings?.review_below ?? 0.8);

  // Everything a run depends on. When it no longer matches the last run, the
  // result on screen is out of date.
  const runKey = $derived(JSON.stringify([file && [file.name, file.size, file.lastModified], model, det, rec, dict, settings, schema.trim(), mdy]));
  const stale = $derived(!!result && !busy && runKey !== lastRun);

  const currentSet = $derived(models?.sets?.find((s) => s.id === model));
  const willDownload = $derived(currentSet?.kind === "pack" && !currentSet.ready);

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
    const ext: Record<string, string> = { markdown: "md", text: "txt", json: "json", extract: "fields.json" };
    return format === "csv" ? `${base}.${csvKind}.csv` : `${base}.${ext[format]}`;
  });

  const lineCount = $derived(result?.pages.reduce((n, p) => n + (p.lines?.length ?? 0), 0) ?? 0);

  // Fields in the order the schema lists them (the server sends them sorted).
  const order = $derived(schemaPaths(parseSchema(schema) ?? []));
  const fields = $derived.by(() => {
    const flat = flattenObjects(result?.extraction.fields ?? {});
    const at = (k: string) => { const i = order.indexOf(k); return i < 0 ? order.length : i; };
    return flat.map((f, i) => [f, i] as const).sort((a, b) => at(a[0][0]) - at(b[0][0]) || a[1] - b[1]).map(([f]) => f);
  });
  // A field with no value is never "found", whatever the source says.
  const found = (k: string, v: unknown) => {
    const src = result?.extraction.sources?.[k];
    return !!src && src.method !== "missing" && hasValue(v);
  };
  const needsReview = $derived(fields.filter(([k, v]) => !found(k, v) || result?.extraction.sources?.[k]?.review).map(([k]) => k));
  const shownFields = $derived(reviewOnly ? fields.filter(([k]) => needsReview.includes(k)) : fields);

  function sourceBox(name: string) {
    const src = result?.extraction.sources?.[name];
    return src?.bbox && src.page ? { page: src.page - 1, box: src.bbox, label: name } : null;
  }
  const peekBox = $derived(peek && peek !== focus?.label ? sourceBox(peek) : null);

  function locate(name: string) {
    const b = sourceBox(name);
    if (!b) return;
    page = b.page;
    focus = b;
    const el = document.querySelector(".page-view");
    if (!el) return;
    // the page column is always on screen when wide; in the rail, bring it into view
    if (!wide) el.scrollIntoView({ behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth", block: "nearest" });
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
      error = `The extraction schema isn't valid JSON: ${sc.message}`;
      return;
    }
    busy = true;
    error = "";
    const key = runKey;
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
      lastRun = key;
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
    const type = format === "csv" ? "text/csv" : format === "markdown" ? "text/markdown" : format === "json" || format === "extract" ? "application/json" : "text/plain";
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([output], { type }));
    a.download = fileName;
    a.click();
    URL.revokeObjectURL(a.href);
  }

  function fmtValue(v: unknown): string {
    if (!hasValue(v)) return "—";
    if (Array.isArray(v)) {
      if (v.every((x) => x === null || typeof x !== "object")) return v.map((x) => String(x ?? "—")).join(", ");
      return `${v.length} row${v.length === 1 ? "" : "s"}`;
    }
    if (typeof v === "object") return JSON.stringify(v);
    return String(v);
  }
</script>

{#snippet pageView()}
  {#if result}
    {@const p = result.pages[page]}
    {#if p}
      <section class="page-view" aria-label="Page {page + 1} of {result.pages.length}">
        <header class="page-head">
          <span class="page-title">{result.name}</span>
          {#if result.pages.length > 1}
            <SegmentedControl
              ariaLabel="Page"
              value={String(page)}
              onchange={(v) => (page = Number(v))}
              options={result.pages.map((_, i) => ({ value: String(i), label: String(i + 1) }))}
            />
          {/if}
        </header>
        <div class="table-top">
          <div class="sheet">
            <img src={p.preview} alt="Page {page + 1} of {result.name}" />
            <svg viewBox="0 0 {p.width} {p.height}" preserveAspectRatio="none" aria-hidden="true">
              {#each p.lines ?? [] as l, i}
                <!-- svelte-ignore a11y_no_static_element_interactions -->
                <rect
                  x={l.bbox.x0} y={l.bbox.y0} width={l.bbox.x1 - l.bbox.x0} height={l.bbox.y1 - l.bbox.y0}
                  class={["line", hover === i && "on", l.confidence < reviewBelow && "low"]}
                  onmouseenter={() => (hover = i)}
                  onmouseleave={() => (hover = null)}
                />
              {/each}
              {#if peekBox && peekBox.page === page}
                {@const b = peekBox.box}
                <rect class="peek" x={b.x0 - 4} y={b.y0 - 4} width={b.x1 - b.x0 + 8} height={b.y1 - b.y0 + 8} rx="4" />
              {/if}
              {#if focus && focus.page === page}
                {@const b = focus.box}
                <rect class="focus" x={b.x0 - 4} y={b.y0 - 4} width={b.x1 - b.x0 + 8} height={b.y1 - b.y0 + 8} rx="4" />
              {/if}
            </svg>
          </div>
        </div>
        <footer class="page-foot">
          {#if hover !== null && p.lines[hover]}
            <p class="hovered"><span class="mono">{p.lines[hover].text}</span> <span class="muted">{(p.lines[hover].confidence * 100).toFixed(0)}% sure</span></p>
          {:else if focus && focus.page === page}
            <p class="hovered">Showing where <span class="mono">{focus.label}</span> was read. <button type="button" class="linkish" onclick={() => (focus = null)}>Clear</button></p>
          {:else}
            <p class="muted">{lineCount} lines read in {(result.elapsed_ms / 1000).toFixed(2)} s. Amber boxes are below {Math.round(reviewBelow * 100)}%.</p>
          {/if}
          {#if result.model_info}
            {@const r = result.model_info.rec}
            <Disclosure title="How the model read it">
              <div class="chips">
                <Chip size="xs" tone="muted" uppercase={false} title="Recogniser input">{r.input}</Chip>
                <Chip size="xs" tone="muted" uppercase={false} title="Recogniser output">{r.output}</Chip>
                <Chip size="xs" tone="muted" uppercase={false}>{r.chars} characters, {r.vocab}</Chip>
                <Chip size="xs" tone="muted" uppercase={false}>{r.norm}, {r.color}{r.words ? ", word by word" : ""}</Chip>
                {#if r.calibrated}<Chip size="xs" tone="info" uppercase={false} title="Chosen by reading rendered test words">calibrated {r.calibrated.replace(/ \(.*/, "")}</Chip>{/if}
              </div>
            </Disclosure>
          {/if}
        </footer>
      </section>
    {/if}
  {/if}
{/snippet}

<div class={["layout", result && wide && "three"]}>
  <aside class="rail" bind:this={rail} aria-label="Document and settings">
    <div class="rail-body">
      <button
        type="button"
        class={["drop", dragging && "drag", file && "has-file"]}
        onclick={() => input.click()}
        ondragover={(e) => { e.preventDefault(); dragging = true; }}
        ondragleave={() => (dragging = false)}
        ondrop={(e) => { e.preventDefault(); dragging = false; pick(e.dataTransfer?.files[0]); }}
      >
        <FileUp size={20} />
        {#if file}
          <strong>{file.name}</strong>
          <span class="muted">{mb(file.size)}. Click or drop to replace.</span>
        {:else}
          <strong>Drop an image or PDF</strong>
          <span class="muted">or click to choose one. PNG, JPEG, TIFF, BMP, WebP{info?.pdf ? " or PDF" : ""}.</span>
        {/if}
      </button>
      <input bind:this={input} type="file" hidden accept="image/*,.pdf" onchange={(e) => pick(e.currentTarget.files?.[0])} />

      <ModelPicker {models} bind:model bind:det bind:rec bind:dict />
      <SchemaBuilder bind:schema suggestion={result?.suggested_schema ?? ""} />
      {#if settings && info}
        <AdvancedSettings bind:settings bind:mdy defaults={info.settings} presets={info.presets} choices={info.adapter_choices} />
      {/if}

      {#if !wide}{@render pageView()}{/if}
    </div>

    <div class="rail-foot">
      {#if error}<Notice tone="error" variant="inline" message={error} />{/if}
      {#if stale}<p class="stale">You changed the settings since this result. Run again to update it.</p>{/if}
      <Button tone="info" surface="solid" class="run" busy={busy} busyLabel="Reading the document" label={stale ? "Run again" : "Run OCR"} disabled={!file} onclick={run}>
        {#if stale}<RotateCcw size={16} />{:else}<ScanText size={16} />{/if}
      </Button>
    </div>
  </aside>

  <Card level="raised" padding="none" class="output">
    {#if !result}
      <EmptyState
        title={busy ? "Reading the document…" : "No document yet"}
        description={busy
          ? willDownload
            ? `The first run with ${currentSet?.name} downloads it (${mb(currentSet?.size ?? 0)}), then reads the page.`
            : "Finding the text lines, then reading each one."
          : "Choose an image or PDF on the left. You'll get Markdown, plain text, JSON, the fields you ask for, and CSV."}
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
            options={(info?.csv_kinds ?? Object.keys(result.csv)).map((k) => ({ value: k, label: csvLabels[k] ?? k }))} />
        {/if}
        <CopyButton text={output} title="Copy {fileName}" />
        <IconButton size="sm" ariaLabel="Download {fileName}" title="Download {fileName}" onclick={download}><Download size={14} /></IconButton>
      </div>
      <div class="body">
        {#if format === "markdown" && !raw}
          <div class="md"><Markdown source={result.markdown} /></div>
        {:else if format === "extract"}
          <div class="stack pad">
            {#if fields.length}
              <div class="row fields-head">
                <h3 class="h">Fields</h3>
                <span class="spacer"></span>
                {#if needsReview.length}
                  <SegmentedControl ariaLabel="Show fields" value={reviewOnly ? "review" : "all"} onchange={(v) => (reviewOnly = v === "review")}
                    options={[{ value: "all", label: `All ${fields.length}` }, { value: "review", label: `To check ${needsReview.length}` }]} />
                {:else}
                  <Chip size="sm" tone="success" uppercase={false}>All {fields.length} found, above {Math.round(reviewBelow * 100)}%</Chip>
                {/if}
              </div>
              <Table scroll="page">
                {#snippet header()}
                  <TableHeaderCell label="Field" /><TableHeaderCell label="Value, and where it was read" fill /><TableHeaderCell label="Confidence" /><TableHeaderCell label="" />
                {/snippet}
                {#each shownFields as [k, v] (k)}
                  {@const src = result.extraction.sources?.[k]}
                  {@const ok = found(k, v)}
                  <tr class={["field-row", focus?.label === k && "focused", !ok && "absent"]}
                    onmouseenter={() => (peek = k)} onmouseleave={() => (peek = null)}>
                    <td class="mono key">{#if k.includes(".")}<span class="parent">{k.slice(0, k.lastIndexOf(".") + 1)}</span>{/if}<span class="leaf">{k.slice(k.lastIndexOf(".") + 1)}</span></td>
                    <td>
                      <span class="value">{fmtValue(v)}</span>
                      {#if src?.bbox && src.page && result.pages[src.page - 1]}
                        <Citation page={result.pages[src.page - 1]} box={src.bbox} label={`${k} on page ${src.page}`}
                          height={src.method === "table" ? 44 : 18} maxWidth={src.method === "table" ? 220 : 200} />
                      {:else if src?.line && src.line !== src.raw}<div class="cite" title="OCR line">“{src.line}”</div>{/if}
                      {#if src && src.method !== "missing"}
                        <span class="method" title={src.raw ? `Read as: ${src.raw}` : undefined}>found by {src.method.replace("_", " ")}{src.page ? ` on page ${src.page}` : ""}</span>
                      {/if}
                    </td>
                    <td class="conf">
                      {#if !ok}
                        <Chip size="xs" tone="danger" uppercase={false} title={src && src.method !== "missing" ? "A source was found, but no value came out of it" : undefined}>no value</Chip>
                      {:else if src}
                        <Chip size="xs" tone={confTone(src.confidence, reviewBelow)} uppercase={false} title={src.review ? "Below the review threshold" : undefined}>
                          {Math.round(src.confidence * 100)}%{src.review ? ", check" : ""}
                        </Chip>
                      {/if}
                    </td>
                    <td>
                      {#if src?.bbox}
                        <button type="button" class="loc" onclick={() => locate(k)} onfocus={() => (peek = k)} onblur={() => (peek = null)}
                          title="Show where {k} was read" aria-label="Show where {k} was read"><LocateFixed size={14} /></button>
                      {/if}
                    </td>
                  </tr>
                {/each}
              </Table>
            {:else}
              <p class="muted hint-line">No fields asked for. Open <b>Extraction schema</b> on the left, or click <b>Suggest</b> there to draft one from this document.</p>
            {/if}
            {#if result.extraction.key_values?.length}
              <h3 class="h">Key/value pairs on the page</h3>
              <Table scroll="page">
                {#snippet header()}<TableHeaderCell label="Label" /><TableHeaderCell label="Value" fill />{/snippet}
                {#each result.extraction.key_values as kv}<tr><td>{kv.key}</td><td>{kv.value}</td></tr>{/each}
              </Table>
            {/if}
            {#if result.extraction.entities?.length}
              <h3 class="h">Dates, amounts and contacts</h3>
              <div class="row">
                {#each result.extraction.entities as e}
                  <Chip size="sm" tone="neutral" uppercase={false} title={e.normalized !== undefined ? `Normalised: ${JSON.stringify(e.normalized)}` : undefined}>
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
            maxHeight="calc(100vh - 190px)"
            class="code"
          />
        {/if}
      </div>
    {/if}
  </Card>

  {#if result && wide}
    <div class="page-col">{@render pageView()}</div>
  {/if}
</div>

<style>
  /* rail | output (| page at 1360 px and up) */
  .layout { display: grid; grid-template-columns: 340px minmax(0, 1fr); gap: var(--space-4); align-items: start; }
  .layout.three { grid-template-columns: 340px minmax(0, 1fr) minmax(340px, 36%); }
  @media (max-width: 900px) { .layout { grid-template-columns: 1fr; } }

  /* The rail scrolls by itself, so Run and the page below it stay reachable. */
  .rail {
    position: sticky; top: var(--space-4); max-height: calc(100vh - 2 * var(--space-4) - 44px);
    display: flex; flex-direction: column; min-height: 0;
    background: var(--bg-surface, var(--bg-primary)); border: 1px solid var(--border-default); border-radius: var(--radius-lg);
  }
  .rail-body { display: flex; flex-direction: column; gap: var(--space-3); padding: var(--space-3); overflow: hidden auto; min-height: 0; }
  .rail-body > :global(*) { min-width: 0; flex-shrink: 0; }
  .rail-foot { display: flex; flex-direction: column; gap: var(--space-2); padding: var(--space-3); border-top: 1px solid var(--border-muted); }
  @media (max-width: 900px) { .rail { position: static; max-height: none; } }
  .rail-foot :global(.run) { width: 100%; justify-content: center; }
  .stale { margin: 0; font-size: var(--font-size-xs); color: var(--accent-amber); }

  .drop {
    display: flex; flex-direction: column; align-items: center; gap: 4px; padding: var(--space-4) var(--space-3);
    border: 1.5px dashed var(--border-default); border-radius: var(--radius-lg); background: var(--bg-inset);
    color: var(--text-primary); font: inherit; cursor: pointer; text-align: center;
  }
  .drop.has-file { padding: var(--space-3); }
  .drop:hover, .drop.drag { border-color: var(--accent-blue); color: var(--accent-blue); }
  .drop .muted { font-size: var(--font-size-xs); }
  .drop strong { overflow-wrap: anywhere; }

  /* The page: a sheet of paper on an inset light table. The one place the
     product shows itself: every box is a line it read. */
  .page-col { position: sticky; top: var(--space-4); }
  .page-view { display: flex; flex-direction: column; min-height: 0; border: 1px solid var(--border-default); border-radius: var(--radius-lg); background: var(--bg-surface, var(--bg-primary)); overflow: hidden; }
  .page-col .page-view { max-height: calc(100vh - 2 * var(--space-4) - 44px); }
  .page-head { display: flex; align-items: center; gap: var(--space-2); padding: var(--space-2) var(--space-3); border-bottom: 1px solid var(--border-muted); min-height: 36px; }
  .page-title { font-weight: 600; font-size: var(--font-size-sm); flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .table-top {
    background: var(--bg-inset); padding: var(--space-4); overflow: auto; min-height: 0; flex: 1;
    background-image: radial-gradient(color-mix(in srgb, var(--text-muted) 18%, transparent) 1px, transparent 1px);
    background-size: 14px 14px;
  }
  .sheet {
    position: relative; line-height: 0; background: #fff; margin: 0 auto; max-width: 100%;
    box-shadow: 0 1px 2px color-mix(in srgb, #000 18%, transparent), 0 8px 24px -8px color-mix(in srgb, #000 30%, transparent);
  }
  .sheet img { width: 100%; display: block; }
  .sheet svg { position: absolute; inset: 0; width: 100%; height: 100%; }
  .sheet rect { vector-effect: non-scaling-stroke; }
  .sheet .line { fill: color-mix(in srgb, var(--accent-blue) 5%, transparent); stroke: color-mix(in srgb, var(--accent-blue) 55%, transparent); stroke-width: 1; }
  .sheet .line.low { stroke: var(--accent-amber); stroke-width: 1.5; fill: color-mix(in srgb, var(--accent-amber) 12%, transparent); }
  .sheet .line.on { fill: color-mix(in srgb, var(--accent-blue) 24%, transparent); stroke: var(--accent-blue); stroke-width: 2; }
  .sheet .peek { fill: color-mix(in srgb, var(--accent-purple) 10%, transparent); stroke: var(--accent-purple); stroke-width: 2; stroke-dasharray: 5 3; }
  .sheet .focus { fill: color-mix(in srgb, var(--accent-purple) 8%, transparent); stroke: var(--accent-purple); stroke-width: 3; animation: pulse 1.2s ease-out 2; }
  @keyframes pulse { 0% { stroke-width: 7; } 100% { stroke-width: 3; } }
  @media (prefers-reduced-motion: reduce) { .sheet .focus { animation: none; } }
  .page-foot { padding: var(--space-2) var(--space-3); border-top: 1px solid var(--border-muted); display: flex; flex-direction: column; gap: var(--space-2); font-size: var(--font-size-sm); }
  .page-foot p { margin: 0; }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; }
  .linkish { border: 0; background: none; padding: 0; font: inherit; color: var(--accent-blue); cursor: pointer; text-decoration: underline; }

  /* output */
  :global(.output) { min-height: 70vh; overflow: hidden; }
  .toolbar { display: flex; align-items: center; gap: var(--space-2); padding: 0 var(--space-3); border-bottom: 1px solid var(--border-muted); flex-wrap: wrap; }
  .body { padding: var(--space-3); }
  .md { padding: var(--space-2) var(--space-4); max-width: 75ch; }
  .pad { padding: var(--space-1); }
  .body :global(.code) { margin: 0; }
  .h { margin: var(--space-2) 0 0; font-size: var(--font-size-md); font-weight: 600; }
  .fields-head .h { margin: 0; }
  .hint-line { margin: 0; }

  .key .parent { display: block; font-size: var(--font-size-xs); color: var(--text-muted); }
  .key .leaf { white-space: nowrap; }
  .value { font-weight: 500; overflow-wrap: anywhere; }
  .absent .value { color: var(--text-muted); font-weight: 400; }
  .method { display: block; margin-top: 2px; font-size: var(--font-size-xs); color: var(--text-secondary); }
  .cite { font-size: var(--font-size-xs); color: var(--text-muted); font-style: italic; margin-top: 2px; }
  .conf { white-space: nowrap; }
  .loc { background: none; border: 0; color: var(--accent-blue); cursor: pointer; padding: 4px; display: inline-flex; border-radius: var(--radius-sm); }
  .loc:hover { background: var(--bg-surface-hover); }
  .loc:focus-visible { outline: 2px solid var(--accent-blue); outline-offset: 1px; }
  .field-row:hover td { background: color-mix(in srgb, var(--accent-purple) 4%, transparent); }
  tr.focused td { background: color-mix(in srgb, var(--accent-purple) 9%, transparent); }
</style>
