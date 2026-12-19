<script lang="ts">
  import {
    Button, Card, Chip, CodeBlock, CopyButton, Disclosure, EmptyState, IconButton, Markdown,
    Notice, SegmentedControl, Tabs, Table, TableHeaderCell,
  } from "@kenn-io/kit-ui";
  import { FileUp, Download, ScanText, LocateFixed, RotateCcw, X, CircleAlert, Check, LoaderCircle, Clock } from "@lucide/svelte";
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

  // The documents in this session, run one after another. The selected one
  // fills the output and the page; "All" sums them up.
  interface Doc { id: number; file: File; status: "idle" | "queued" | "running" | "done" | "error"; result?: ProcessResult; error?: string; key?: string }
  let docs = $state<Doc[]>([]);
  let sel = $state(0);
  let seq = 0;
  let batchTotal = $state(0);
  let batchDone = $state(0);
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
  let page = $state(0);
  let format = $state("markdown");
  let raw = $state(false);
  let csvKind = $state("tables");
  let dragging = $state(false);
  let hover = $state<number | null>(null);
  let wide = $state(false);
  let input: HTMLInputElement;
  let rail = $state<HTMLElement>();

  const cur = $derived(docs[sel] as Doc | undefined);
  const file = $derived(cur?.file ?? null);
  const result = $derived(cur?.result ?? null);
  const multi = $derived(docs.length > 1);


  const baseFormats = [
    { id: "markdown", label: "Markdown" },
    { id: "text", label: "Text" },
    { id: "json", label: "JSON" },
    { id: "extract", label: "Fields" },
    { id: "csv", label: "CSV" },
  ];
  const formats = $derived(multi ? [{ id: "batch", label: `All ${docs.length}` }, ...baseFormats] : baseFormats);
  $effect(() => {
    if (!multi && format === "batch") format = "markdown";
  });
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

  // Everything a run depends on but the file. A document whose result came
  // from other settings is out of date.
  const runKey = $derived(JSON.stringify([model, det, rec, dict, settings, schema.trim(), mdy]));
  const pending = $derived(docs.filter((d) => d.status !== "queued" && d.status !== "running" && d.key !== runKey));
  const stale = $derived(!busy && docs.some((d) => d.result && d.key !== runKey));

  const currentSet = $derived(models?.sets?.find((s) => s.id === model));
  const willDownload = $derived(currentSet?.kind === "pack" && !currentSet.ready);

  const output = $derived.by(() => {
    if (!result || format === "batch") return "";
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
  const foundIn = (r: ProcessResult | null | undefined, k: string, v: unknown) => {
    const src = r?.extraction.sources?.[k];
    return !!src && src.method !== "missing" && hasValue(v);
  };
  const found = (k: string, v: unknown) => foundIn(result, k, v);

  /** Per-document field summary, for the list and the All tab. */
  function stats(r: ProcessResult) {
    const flat = flattenObjects(r.extraction.fields ?? {});
    let missing = 0, check = 0, low = 1;
    for (const [k, v] of flat) {
      const src = r.extraction.sources?.[k];
      if (!foundIn(r, k, v)) missing++;
      else {
        if (src?.review) check++;
        low = Math.min(low, src?.confidence ?? 1);
      }
    }
    return { total: flat.length, missing, check, low: flat.length > missing ? low : 0, lines: r.pages.reduce((n, p) => n + (p.lines?.length ?? 0), 0) };
  }
  function summary(d: Doc): string {
    if (d.status === "queued") return "waiting";
    if (d.status === "running") return "reading…";
    if (d.status === "error") return d.error ?? "failed";
    if (!d.result) return mb(d.file.size);
    const s = stats(d.result);
    const out = d.key !== runKey ? " · out of date" : "";
    if (!s.total) return `${s.lines} lines · ${d.result.pages.length === 1 ? "1 page" : `${d.result.pages.length} pages`}${out}`;
    const todo = s.missing + s.check;
    return (todo ? `${todo} of ${s.total} fields to check` : `all ${s.total} fields found`) + out;
  }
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

  const accepted = (f: File) => /^image\//.test(f.type) || /\.(pdf|png|jpe?g|tiff?|bmp|webp)$/i.test(f.name);

  // New files join the list and are read straight away.
  function add(list: FileList | File[] | null | undefined) {
    const fs = [...(list ?? [])].filter(accepted);
    if (!fs.length) {
      if (list?.length) error = "Only images and PDFs can be read.";
      return;
    }
    const at = docs.length;
    docs.push(...fs.map((f) => ({ id: ++seq, file: f, status: "idle" as const })));
    select(at);
    run(docs.slice(at));
  }

  function select(i: number) {
    sel = i;
    page = 0;
    focus = null;
    hover = null;
  }

  function drop(d: Doc) {
    const i = docs.indexOf(d);
    if (i < 0 || d.status === "running") return;
    docs.splice(i, 1);
    if (sel > i || sel >= docs.length) select(Math.max(0, sel - 1));
  }

  function clearAll() {
    if (busy) return;
    docs = [];
    select(0);
  }

  // Queue documents: every out-of-date one by default, or all of them again.
  function run(only?: Doc[]) {
    if (!docs.length) return;
    const sc = checkSchema(schema);
    if (!sc.ok) {
      error = `The extraction schema isn't valid JSON: ${sc.message}`;
      return;
    }
    error = "";
    const todo = (only ?? (pending.length ? pending : docs)).filter((d) => d.status !== "queued" && d.status !== "running");
    for (const d of todo) d.status = "queued";
    batchTotal += todo.length;
    pump();
  }

  // Reads queued documents one at a time, each with the settings of the
  // moment it starts.
  async function pump() {
    if (busy) return;
    busy = true;
    const ranSchema = !!schema.trim();
    let next: Doc | undefined;
    while ((next = docs.find((d) => d.status === "queued"))) {
      const d = next;
      d.status = "running";
      const key = runKey;
      const fd = new FormData();
      fd.append("file", d.file);
      fd.append("model", model);
      if (det) fd.append("det", det);
      if (rec) fd.append("rec", rec);
      if (dict) fd.append("dict", dict);
      if (settings) fd.append("settings", JSON.stringify(settings));
      if (schema.trim()) fd.append("schema", schema);
      if (mdy) fd.append("mdy", "1");
      try {
        d.result = await api<ProcessResult>("/api/process", { method: "POST", body: fd });
        d.key = key;
        d.status = "done";
        d.error = undefined;
        if (d === cur) { page = 0; focus = null; }
      } catch (e) {
        d.status = "error";
        d.error = (e as Error).message;
        d.key = key; // retried only when something changes, or on "again"
      }
      batchDone++;
      if (batchDone === 1) onmodels(); // a first run may have downloaded a language pack
    }
    busy = false;
    batchTotal = batchDone = 0;
    if (ranSchema && format !== "batch") format = "extract";
  }

  const runLabel = $derived(
    !multi
      ? stale ? "Run again" : "Run OCR"
      : pending.length ? `Read ${pending.length} document${pending.length === 1 ? "" : "s"}` : `Read all ${docs.length} again`,
  );
  const busyLabel = $derived(multi || batchTotal > 1 ? `Reading ${Math.min(batchDone + 1, batchTotal)} of ${batchTotal}` : "Reading the document");

  // ---- the All tab ----
  const doneDocs = $derived(docs.filter((d) => d.result));
  async function exportBatch(kind: "csv" | "jsonl") {
    const recs = doneDocs.map((d) => d.result!.record);
    let body: string;
    if (kind === "jsonl") body = recs.map((r) => JSON.stringify(r)).join("\n") + "\n";
    else {
      const r = await fetch("/api/records.csv", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(recs) });
      if (!r.ok) { error = (await r.json().catch(() => ({ error: r.statusText }))).error; return; }
      body = await r.text();
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([body], { type: kind === "csv" ? "text/csv" : "application/x-ndjson" }));
    a.download = kind === "csv" ? "records.csv" : "records.jsonl";
    a.click();
    URL.revokeObjectURL(a.href);
  }
  function open(i: number) {
    select(i);
    format = docs[i]?.result && schema.trim() ? "extract" : "markdown";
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
        class={["drop", dragging && "drag", docs.length && "has-file"]}
        onclick={() => input.click()}
        ondragover={(e) => { e.preventDefault(); dragging = true; }}
        ondragleave={() => (dragging = false)}
        ondrop={(e) => { e.preventDefault(); dragging = false; add(e.dataTransfer?.files); }}
      >
        <FileUp size={docs.length ? 16 : 20} />
        {#if docs.length}
          <span class="add">Add more documents</span>
        {:else}
          <strong>Drop images or PDFs</strong>
          <span class="muted">or click to choose. One, or a whole batch. PNG, JPEG, TIFF, BMP, WebP{info?.pdf ? " or PDF" : ""}.</span>
        {/if}
      </button>
      <input bind:this={input} type="file" hidden multiple accept="image/*,.pdf"
        onchange={(e) => { add(e.currentTarget.files); e.currentTarget.value = ""; }} />

      {#if docs.length}
        <div class="docs">
          {#if multi}
            <div class="docs-head">
              <span class="muted">{docs.length} documents{doneDocs.length < docs.length ? `, ${doneDocs.length} read` : ""}</span>
              <span class="spacer"></span>
              <button type="button" class="linkish" disabled={busy} onclick={clearAll}>Clear all</button>
            </div>
          {/if}
          <ul class="doc-list" aria-label="Documents">
            {#each docs as d, i (d.id)}
              {@const s = d.result ? stats(d.result) : null}
              {@const warn = d.status === "error" || (s && s.missing + s.check > 0)}
              <li class={["doc", i === sel && "on"]}>
                <button type="button" class="doc-pick" aria-current={i === sel ? "true" : undefined} onclick={() => select(i)}>
                  <span class={["state", d.status, warn && "warn", d.result && d.key !== runKey && "old"]} aria-hidden="true">
                    {#if d.status === "running"}<LoaderCircle size={14} />
                    {:else if d.status === "queued"}<Clock size={14} />
                    {:else if warn}<CircleAlert size={14} />
                    {:else if d.status === "done"}<Check size={14} />
                    {:else}<FileUp size={14} />{/if}
                  </span>
                  <span class="doc-text">
                    <span class="doc-name">{d.file.name}</span>
                    <span class={["doc-meta", d.status === "error" && "err"]}>{summary(d)}</span>
                  </span>
                </button>
                <IconButton size="sm" ariaLabel="Remove {d.file.name} from the list" disabled={d.status === "running"} onclick={() => drop(d)}><X size={13} /></IconButton>
              </li>
            {/each}
          </ul>
        </div>
      {/if}

      <ModelPicker {models} bind:model bind:det bind:rec bind:dict />
      <SchemaBuilder bind:schema suggestion={result?.suggested_schema ?? ""} />
      {#if settings && info}
        <AdvancedSettings bind:settings bind:mdy defaults={info.settings} presets={info.presets} choices={info.adapter_choices} />
      {/if}

      {#if !wide}{@render pageView()}{/if}
    </div>

    <div class="rail-foot">
      {#if error}<Notice tone="error" variant="inline" message={error} />{/if}
      {#if stale}<p class="stale">You changed the settings since {multi ? "some of these results" : "this result"}. Run again to update {multi ? "them" : "it"}.</p>{/if}
      <Button tone="info" surface="solid" class="run" busy={busy && batchTotal <= 1} busyLabel={busyLabel}
        label={busy && batchTotal > 1 ? busyLabel : runLabel} disabled={!docs.length || busy} onclick={() => run()}>
        {#if busy && batchTotal > 1}<LoaderCircle size={16} class="spinning" />{:else if stale}<RotateCcw size={16} />{:else}<ScanText size={16} />{/if}
      </Button>
      {#if busy && batchTotal > 1}
        <div class="progress" role="progressbar" aria-label="Documents read" aria-valuemin={0} aria-valuemax={batchTotal} aria-valuenow={batchDone}>
          <span style:width="{(batchDone / batchTotal) * 100}%"></span>
        </div>
      {:else if multi && cur && !busy && pending.length > 1 && pending.includes(cur)}
        <button type="button" class="linkish small" onclick={() => run([cur])}>Read only {cur.file.name}</button>
      {/if}
    </div>
  </aside>

  <Card level="raised" padding="none" class="output">
    {#if !result && !multi}
      {#if cur?.status === "error"}
        <div class="pad-lg"><Notice tone="error" title="Couldn't read {cur.file.name}" message={cur.error} /></div>
      {:else}
      <EmptyState
        title={busy ? "Reading the document…" : "No document yet"}
        description={busy
          ? willDownload
            ? `The first run with ${currentSet?.name} downloads it (${mb(currentSet?.size ?? 0)}), then reads the page.`
            : "Finding the text lines, then reading each one."
          : "Choose images or PDFs on the left. You'll get Markdown, plain text, JSON, the fields you ask for, and CSV; for a batch, one row per document."}
        align="center"
      />
      {/if}
    {:else}
      <div class="toolbar">
        <Tabs tabs={formats} bind:value={format} ariaLabel="Output format" />
        <span class="spacer"></span>
        {#if format === "batch"}
          <Button size="sm" surface="outline" disabled={!doneDocs.length} onclick={() => exportBatch("csv")} title="One row per document: a column per field, plus min_confidence and review">
            <Download size={14} /> CSV
          </Button>
          <Button size="sm" surface="outline" disabled={!doneDocs.length} onclick={() => exportBatch("jsonl")} title="One JSON record per line: fields, confidence, review and sources">
            <Download size={14} /> JSONL
          </Button>
        {:else if result && format === "markdown"}
          <SegmentedControl ariaLabel="Markdown view" value={raw ? "raw" : "rendered"} onchange={(v) => (raw = v === "raw")}
            options={[{ value: "rendered", label: "Rendered" }, { value: "raw", label: "Source" }]} />
        {:else if result && format === "csv"}
          <SegmentedControl ariaLabel="CSV content" value={csvKind} onchange={(v) => (csvKind = v)}
            options={(info?.csv_kinds ?? Object.keys(result.csv)).map((k) => ({ value: k, label: csvLabels[k] ?? k }))} />
        {/if}
        {#if result && format !== "batch"}
          <CopyButton text={output} title="Copy {fileName}" />
          <IconButton size="sm" ariaLabel="Download {fileName}" title="Download {fileName}" onclick={download}><Download size={14} /></IconButton>
        {/if}
      </div>
      <div class="body">
        {#if format === "batch"}
          <div class="stack pad">
            {#if !schema.trim()}
              <p class="muted hint-line">Add an <b>Extraction schema</b> on the left to get the same fields from every document. The CSV then has one row per document and a column per field.</p>
            {/if}
            <Table scroll="page">
              {#snippet header()}
                <TableHeaderCell label="Document" fill /><TableHeaderCell label="Fields" /><TableHeaderCell label="To check" numeric /><TableHeaderCell label="Lowest" numeric />
              {/snippet}
              {#each docs as d, i (d.id)}
                {@const st = d.result ? stats(d.result) : null}
                <tr class={["batch-row", i === sel && "focused"]}>
                  <td>
                    <button type="button" class="doc-link" onclick={() => open(i)}>{d.file.name}</button>
                    {#if d.status !== "done"}<span class={["doc-meta", d.status === "error" && "err"]}>{summary(d)}</span>
                    {:else if d.key !== runKey}<span class="doc-meta">out of date</span>{/if}
                  </td>
                  <td class="nowrap">{#if st}{st.total ? `${st.total - st.missing} of ${st.total} found` : `${st.lines} lines`}{/if}</td>
                  <td class="num">
                    {#if st?.total}
                      {#if st.missing + st.check}<Chip size="xs" tone="warning" uppercase={false}>{st.missing + st.check}</Chip>{:else}<span class="ok">none</span>{/if}
                    {/if}
                  </td>
                  <td class="num">{#if st?.total && st.total > st.missing}<Chip size="xs" tone={confTone(st.low, reviewBelow)} uppercase={false}>{Math.round(st.low * 100)}%</Chip>{/if}</td>
                </tr>
              {/each}
            </Table>
          </div>
        {:else if !result}
          {#if cur?.status === "error"}
            <Notice tone="error" title="Couldn't read {cur.file.name}" message={cur.error} />
          {:else}
            <EmptyState title={cur?.status === "running" ? `Reading ${cur.file.name}…` : `${cur?.file.name ?? "This document"} is waiting its turn`} align="center" />
          {/if}
        {:else if format === "markdown" && !raw}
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
  .rail-foot :global(.spinning) { animation: spin 1s linear infinite; }
  .progress { height: 4px; border-radius: 2px; background: var(--bg-inset); overflow: hidden; }
  .progress span { display: block; height: 100%; background: var(--accent-blue); transition: width .3s; }
  .small { font-size: var(--font-size-xs); align-self: center; }
  .linkish:disabled { color: var(--text-muted); cursor: default; text-decoration: none; }

  /* the document list */
  .add { font-size: var(--font-size-sm); }
  .drop.has-file { flex-direction: row; justify-content: center; gap: var(--space-2); padding: var(--space-2) var(--space-3); }
  .docs { display: flex; flex-direction: column; gap: var(--space-1); }
  .docs-head { display: flex; align-items: center; font-size: var(--font-size-xs); }
  .doc-list { list-style: none; margin: 0; padding: 0; max-height: 260px; overflow: auto; border: 1px solid var(--border-muted); border-radius: var(--radius-md, 6px); }
  .doc { display: flex; align-items: center; gap: 2px; padding-right: var(--space-1); border-top: 1px solid var(--border-muted); }
  .doc:first-child { border-top: 0; }
  .doc.on { background: var(--selected-bg, var(--bg-inset)); box-shadow: inset 3px 0 0 var(--accent-blue); }
  .doc-pick { flex: 1; min-width: 0; display: flex; align-items: flex-start; gap: var(--space-2); padding: 6px var(--space-2); background: none; border: 0; font: inherit; color: inherit; text-align: left; cursor: pointer; }
  .doc-pick:hover { background: var(--bg-surface-hover); }
  .doc-text { display: flex; flex-direction: column; min-width: 0; }
  .doc-name { font-size: var(--font-size-sm); font-weight: 500; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .doc-meta { font-size: var(--font-size-xs); color: var(--text-muted); overflow-wrap: anywhere; }
  .doc-meta.err { color: var(--accent-red); }
  .state { display: inline-flex; margin-top: 2px; color: var(--text-muted); }
  .state.done { color: var(--accent-green); }
  .state.warn { color: var(--accent-amber); }
  .state.error { color: var(--accent-red); }
  .state.old { opacity: .55; }
  .state.running :global(svg) { animation: spin 1s linear infinite; color: var(--accent-blue); }
  @keyframes spin { to { transform: rotate(360deg); } }
  @media (prefers-reduced-motion: reduce) { .state.running :global(svg) { animation-duration: 4s; } }
  .pad-lg { padding: var(--space-4); }
  .doc-link { background: none; border: 0; padding: 0; font: inherit; font-weight: 500; color: var(--accent-blue); cursor: pointer; text-align: left; overflow-wrap: anywhere; }
  .doc-link:hover { text-decoration: underline; }
  .batch-row .doc-meta { display: block; }
  .nowrap { white-space: nowrap; }
  .num { text-align: right; }
  .ok { color: var(--text-muted); font-size: var(--font-size-xs); }

  .drop {
    display: flex; flex-direction: column; align-items: center; gap: 4px; padding: var(--space-4) var(--space-3);
    border: 1.5px dashed var(--border-default); border-radius: var(--radius-lg); background: var(--bg-inset);
    color: var(--text-primary); font: inherit; cursor: pointer; text-align: center;
  }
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
