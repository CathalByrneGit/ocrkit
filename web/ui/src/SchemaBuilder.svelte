<script lang="ts">
  import { Button, Disclosure, IconButton, SegmentedControl, SelectDropdown, TextInput } from "@kenn-io/kit-ui";
  import { CornerDownRight, Plus, Sparkles, Trash2 } from "@lucide/svelte";
  import { containerTypes, countLeaves, isContainer, newNode, parseSchema, scalarTypes, serialiseSchema, type FieldNode } from "./schema";

  interface Props {
    schema: string;
    suggestion?: string;
    open?: boolean;
  }
  let { schema = $bindable(), suggestion = "", open = $bindable(false) }: Props = $props();

  const typeOptions = [...scalarTypes.map((t) => ({ value: t, label: t })), ...containerTypes];
  const elemOptions = scalarTypes.map((t) => ({ value: t, label: `of ${t}` }));

  let view = $state<"builder" | "json">("builder");
  let nodes = $state<FieldNode[]>(parseSchema(schema) ?? []);
  let jsonError = $state("");
  const count = $derived(countLeaves(nodes));

  function update() {
    schema = serialiseSchema(nodes);
  }
  function setType(n: FieldNode, t: string) {
    n.type = t;
    // a new group or table starts with one empty sub-field to fill in
    if (isContainer(t) && !n.children.length) n.children.push(newNode());
    update();
  }
  function setView(v: string) {
    if (v === "builder") {
      const parsed = parseSchema(schema);
      if (!parsed) {
        jsonError = "Fix the JSON before switching back to the builder.";
        return;
      }
      nodes = parsed;
    }
    jsonError = "";
    view = v as "builder" | "json";
  }
  function suggest() {
    const parsed = parseSchema(suggestion);
    if (!parsed) return;
    nodes = parsed;
    schema = suggestion.trim();
    open = true;
  }
</script>

{#snippet fieldRows(list: FieldNode[], depth: number, parent: string)}
  {#each list as n, i}
    <div class="name" style="padding-left: {depth * 1.25}rem">
      {#if depth > 0}<CornerDownRight size={12} class="nest" />{/if}
      <TextInput size="sm" block value={n.name} placeholder={depth ? "name" : "total"} ariaLabel={parent ? `Field name in ${parent}` : "Field name"}
        oninput={(v) => { n.name = v; update(); }} />
    </div>
    <SelectDropdown value={n.type} options={typeOptions} onchange={(v) => setType(n, v)} title="Value type" />
    <div class="labels">
      {#if n.type === "list"}
        <SelectDropdown value={n.elem} options={elemOptions} onchange={(v) => { n.elem = v; update(); }} title="Item type" />
      {/if}
      <TextInput size="sm" block value={n.labels} placeholder={isContainer(n.type) ? (n.type === "table" ? "items, line items" : "bill to, customer") : "amount due, balance"}
        ariaLabel="Labels" oninput={(v) => { n.labels = v; update(); }} />
    </div>
    <IconButton size="sm" ariaLabel="Remove {n.name || 'field'}" onclick={() => { list.splice(i, 1); update(); }}><Trash2 size={14} /></IconButton>
    {#if isContainer(n.type)}
      {@render fieldRows(n.children, depth + 1, n.name)}
      <div class="add" style="padding-left: {(depth + 1) * 1.25}rem">
        <Button size="sm" surface="soft" onclick={() => { n.children.push(newNode()); }}>
          <Plus size={14} /> {n.type === "table" ? "Add column" : "Add field"} to {n.name || "group"}
        </Button>
      </div>
    {/if}
  {/each}
{/snippet}

<Disclosure bind:open title="Extraction schema">
  {#snippet meta()}
    <span class="muted meta">{count ? `${count} field${count === 1 ? "" : "s"}` : "optional"}</span>
  {/snippet}
  <div class="stack">
    <div class="row">
      <SegmentedControl ariaLabel="Schema editor" value={view} onchange={setView}
        options={[{ value: "builder", label: "Fields" }, { value: "json", label: "JSON" }]} />
      <span class="spacer"></span>
      <Button size="sm" surface="soft" tone="info" disabled={!suggestion} onclick={suggest}
        title={suggestion ? "Fill the schema from this document's key/values, sections and tables" : "Run OCR on a sample first"}>
        <Sparkles size={14} /> Suggest from document
      </Button>
    </div>

    {#if view === "builder"}
      {#if nodes.length}
        <div class="rows">
          <span class="h">Field</span><span class="h">Type</span><span class="h">Labels on the page</span><span></span>
          {@render fieldRows(nodes, 0, "")}
        </div>
        <p class="muted hint">Use <b>group</b> for nested objects such as <code>bill_to.email</code>, <b>table rows</b> for repeated line items, and <b>list</b> for bullet lists.</p>
      {:else}
        <p class="muted hint">No fields yet. Add them, or run OCR on a sample and click "Suggest from document".</p>
      {/if}
      <div><Button size="sm" surface="outline" onclick={() => { nodes.push(newNode()); }}><Plus size={14} /> Add field</Button></div>
    {:else}
      <textarea class="json" bind:value={schema} spellcheck="false"
        placeholder={'{"invoice_number": "string", "bill_to": {"name": "string", "email": "email"}}'}></textarea>
      <p class="muted hint">A field map (objects nest), <code>{'{"fields": {…}}'}</code>, or a JSON Schema with <code>properties</code>, <code>items</code> and <code>$ref</code> (as Pydantic and Zod emit).</p>
    {/if}
    {#if jsonError}<p class="err">{jsonError}</p>{/if}
  </div>
</Disclosure>

<style>
  .meta { font-size: var(--font-size-xs); }
  .rows { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(0, 8rem) minmax(0, 1fr) auto; gap: var(--space-2); align-items: center; }
  .rows :global(.kit-select-dropdown) { min-width: 0; }
  .name > :global(.kit-text-input) { flex: 1; min-width: 0; }
  .name { display: flex; align-items: center; gap: var(--space-1); min-width: 0; }
  .name :global(.nest) { color: var(--text-muted); flex: none; }
  .labels { display: flex; gap: var(--space-1); min-width: 0; }
  .labels > :global(*:last-child) { flex: 1; min-width: 0; }
  .add { grid-column: 1 / -1; margin-top: calc(-1 * var(--space-1)); }
  .h { font-size: var(--font-size-2xs); color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .json {
    width: 100%; box-sizing: border-box; min-height: 140px; resize: vertical; font-family: var(--font-mono); font-size: var(--font-size-xs);
    background: var(--bg-inset); color: var(--text-primary); border: 1px solid var(--border-control, var(--border-default));
    border-radius: var(--radius-md); padding: var(--space-2);
  }
  .hint { font-size: var(--font-size-xs); margin: 0; }
  .err { color: var(--accent-red); font-size: var(--font-size-xs); margin: 0; }
</style>
