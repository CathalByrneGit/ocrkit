<script lang="ts">
  import { Button, Disclosure, IconButton, SegmentedControl, SelectDropdown, TextInput } from "@kenn-io/kit-ui";
  import { Plus, Sparkles, Trash2 } from "@lucide/svelte";

  interface Props {
    schema: string;
    suggestion?: string;
    open?: boolean;
  }
  let { schema = $bindable(), suggestion = "", open = $bindable(false) }: Props = $props();

  type Row = { name: string; type: string; labels: string; columns: string };
  const types = ["string", "number", "integer", "money", "date", "email", "phone", "url", "boolean", "array"];
  const typeOptions = types.map((t) => ({ value: t, label: t === "array" ? "table rows" : t }));

  let view = $state<"builder" | "json">("builder");
  let rows = $state<Row[]>(parse(schema) ?? []);
  let jsonError = $state("");

  // Accept every schema format the server does and map it to rows.
  function parse(text: string): Row[] | null {
    if (!text.trim()) return [];
    let obj: Record<string, unknown>;
    try {
      obj = JSON.parse(text);
    } catch {
      return null;
    }
    const fields = (obj.fields ?? obj.properties ?? obj) as Record<string, unknown>;
    const toRow = (name: string, v: unknown): Row => {
      if (typeof v === "string") return { name, type: v, labels: "", columns: "" };
      const f = (v ?? {}) as { type?: string; labels?: string[]; items?: Record<string, unknown> & { properties?: Record<string, unknown> } };
      const items = f.items?.properties ?? f.items;
      const columns = items && typeof items === "object"
        ? Object.entries(items).map(([k, c]) => `${k}:${typeof c === "string" ? c : ((c as { type?: string })?.type ?? "string")}`).join(", ")
        : "";
      return { name, type: f.type ?? "string", labels: (f.labels ?? []).join(", "), columns };
    };
    return Object.entries(fields).filter(([k]) => k !== "type").map(([k, v]) => toRow(k, v));
  }

  function serialise(rs: Row[]): string {
    const fields: Record<string, unknown> = {};
    for (const r of rs) {
      if (!r.name.trim()) continue;
      const f: Record<string, unknown> = { type: r.type };
      const labels = r.labels.split(",").map((s) => s.trim()).filter(Boolean);
      if (labels.length) f.labels = labels;
      if (r.type === "array") {
        f.items = Object.fromEntries(
          r.columns.split(",").map((c) => c.trim()).filter(Boolean).map((c) => {
            const [k, t] = c.split(":").map((s) => s.trim());
            return [k, t || "string"];
          }),
        );
      }
      fields[r.name.trim()] = f;
    }
    return Object.keys(fields).length ? JSON.stringify({ fields }, null, 2) : "";
  }

  function update() {
    schema = serialise(rows);
  }
  function edit(i: number, patch: Partial<Row>) {
    rows[i] = { ...rows[i], ...patch };
    update();
  }
  function setView(v: string) {
    if (v === "builder") {
      const parsed = parse(schema);
      if (!parsed) {
        jsonError = "Fix the JSON before switching back to the builder.";
        return;
      }
      rows = parsed;
    }
    jsonError = "";
    view = v as "builder" | "json";
  }
  function suggest() {
    const parsed = parse(suggestion);
    if (!parsed) return;
    rows = parsed;
    schema = suggestion.trim();
    open = true;
  }
</script>

<Disclosure bind:open title="Extraction schema">
  {#snippet meta()}
    <span class="muted meta">{rows.filter((r) => r.name).length ? `${rows.filter((r) => r.name).length} fields` : "optional"}</span>
  {/snippet}
  <div class="stack">
    <div class="row">
      <SegmentedControl ariaLabel="Schema editor" value={view} onchange={setView}
        options={[{ value: "builder", label: "Fields" }, { value: "json", label: "JSON" }]} />
      <span class="spacer"></span>
      <Button size="sm" surface="soft" tone="info" disabled={!suggestion} onclick={suggest}
        title={suggestion ? "Fill the schema from this document's key/values and tables" : "Run OCR on a sample first"}>
        <Sparkles size={14} /> Suggest from document
      </Button>
    </div>

    {#if view === "builder"}
      {#if rows.length}
        <div class="rows">
          <span class="h">Field</span><span class="h">Type</span><span class="h">Labels on the page</span><span></span>
          {#each rows as r, i}
            <TextInput size="sm" value={r.name} placeholder="total" ariaLabel="Field name" oninput={(v) => edit(i, { name: v })} />
            <SelectDropdown value={r.type} options={typeOptions} onchange={(v) => edit(i, { type: v })} title="Value type" />
            {#if r.type === "array"}
              <TextInput size="sm" value={r.columns} placeholder="item:string, qty:integer, price:money" ariaLabel="Columns" oninput={(v) => edit(i, { columns: v })} />
            {:else}
              <TextInput size="sm" value={r.labels} placeholder="amount due, balance" ariaLabel="Labels" oninput={(v) => edit(i, { labels: v })} />
            {/if}
            <IconButton size="sm" ariaLabel="Remove {r.name || 'field'}" onclick={() => { rows.splice(i, 1); update(); }}><Trash2 size={14} /></IconButton>
          {/each}
        </div>
      {:else}
        <p class="muted hint">No fields yet. Add them, or run OCR on a sample and click "Suggest from document".</p>
      {/if}
      <div><Button size="sm" surface="outline" onclick={() => { rows.push({ name: "", type: "string", labels: "", columns: "" }); }}><Plus size={14} /> Add field</Button></div>
    {:else}
      <textarea class="json" bind:value={schema} spellcheck="false"
        placeholder={'{"invoice_number": "string", "date": "date", "total": "money"}'}></textarea>
      <p class="muted hint">A field map, <code>{'{"fields": {…}}'}</code> or a JSON Schema.</p>
    {/if}
    {#if jsonError}<p class="err">{jsonError}</p>{/if}
  </div>
</Disclosure>

<style>
  .meta { font-size: var(--font-size-xs); }
  .rows { display: grid; grid-template-columns: minmax(0, 1.1fr) auto minmax(0, 1.6fr) auto; gap: var(--space-2); align-items: center; }
  .h { font-size: var(--font-size-2xs); color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .json {
    width: 100%; box-sizing: border-box; min-height: 140px; resize: vertical; font-family: var(--font-mono); font-size: var(--font-size-xs);
    background: var(--bg-inset); color: var(--text-primary); border: 1px solid var(--border-control, var(--border-default));
    border-radius: var(--radius-md); padding: var(--space-2);
  }
  .hint { font-size: var(--font-size-xs); margin: 0; }
  .err { color: var(--accent-red); font-size: var(--font-size-xs); margin: 0; }
</style>
