<script lang="ts">
  import { Button, Disclosure, IconButton, ScrollBox, SegmentedControl, SelectDropdown, TextInput } from "@kenn-io/kit-ui";
  import { ChevronRight, CircleAlert, CircleCheck, ClipboardPaste, Plus, Sparkles, Tag, Trash2 } from "@lucide/svelte";
  import { checkSchema, containerTypes, countLeaves, isContainer, newNode, parseSchema, scalarTypes, serialiseSchema, type FieldNode } from "./schema";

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
  const check = $derived(view === "json" ? checkSchema(schema) : { ok: true, message: "", nodes: null });
  // in the JSON view the count follows the text being edited
  const shown = $derived(view === "json" && check.nodes ? countLeaves(check.nodes) : count);
  const groups = $derived(nodes.filter((n) => isContainer(n.type)));
  const anyOpen = $derived(groups.some((n) => !n.collapsed));

  function update() {
    schema = serialiseSchema(nodes);
  }
  function setType(n: FieldNode, t: string) {
    n.type = t;
    // a new group or table starts open with one empty sub-field to fill in
    if (isContainer(t)) {
      n.collapsed = false;
      if (!n.children.length) n.children.push(newNode());
    }
    update();
  }
  function setView(v: string) {
    if (v === "builder") {
      const c = checkSchema(schema);
      if (!c.nodes) {
        jsonError = `Fix the JSON before switching back to the builder. ${c.message}`;
        return;
      }
      nodes = c.nodes;
    }
    jsonError = "";
    view = v as "builder" | "json";
  }
  function collapseAll(nodes: FieldNode[], c: boolean) {
    for (const n of nodes) {
      if (isContainer(n.type)) {
        n.collapsed = c;
        collapseAll(n.children, c);
      }
    }
  }
  function suggest() {
    const parsed = parseSchema(suggestion);
    if (!parsed) return;
    // a suggested schema is long: start with groups closed
    collapseAll(parsed, true);
    nodes = parsed;
    schema = suggestion.trim();
    open = true;
  }
  // loadText takes pasted JSON: valid schemas fill the builder, anything
  // else opens the JSON view with the problem shown
  function loadText(text: string) {
    open = true;
    schema = text.trim();
    const c = checkSchema(schema);
    if (c.ok && c.nodes) {
      collapseAll(c.nodes, countLeaves(c.nodes) > 8);
      nodes = c.nodes;
      schema = serialiseSchema(nodes) || schema;
      jsonError = "";
      view = "builder";
    } else {
      view = "json";
    }
  }
  async function pasteClipboard() {
    try {
      const text = await navigator.clipboard.readText();
      if (text.trim()) {
        loadText(text);
        return;
      }
    } catch {
      // no clipboard permission: fall back to pasting into the editor
    }
    view = "json";
    jsonError = "";
    queueMicrotask(() => document.querySelector<HTMLTextAreaElement>("textarea.json")?.focus());
  }
  // Ctrl/Cmd+V over the field list (not inside an input) imports JSON
  function onPaste(e: ClipboardEvent) {
    const t = e.target as HTMLElement;
    if (t.closest("input, textarea, [contenteditable]")) return;
    const text = e.clipboardData?.getData("text") ?? "";
    if (!/^\s*[{\[]/.test(text)) return;
    e.preventDefault();
    loadText(text);
  }
  function add(list: FieldNode[]) {
    list.push(newNode());
  }
  function summary(n: FieldNode): string {
    const named = n.children.filter((c) => c.name.trim());
    const k = countLeaves(n.children);
    const head = named.slice(0, 3).map((c) => c.name).join(", ");
    return `${k} ${n.type === "table" ? "column" : "field"}${k === 1 ? "" : "s"}${head ? ": " + head + (named.length > 3 ? "…" : "") : ""}`;
  }
  // a placeholder in the field's own words: bill_to → "e.g. Bill to, …"
  function labelHint(n: FieldNode): string {
    const words = n.name.trim().replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_\-.]+/g, " ").trim();
    const first = words ? words[0].toUpperCase() + words.slice(1).toLowerCase() : "";
    const other = n.type === "table" ? "Items" : isContainer(n.type) ? "Customer" : "Amount due";
    return `Labels on the page, e.g. ${first || other}`;
  }
</script>

{#snippet fieldList(list: FieldNode[], parent: string)}
  {#each list as n, i (n)}
    {@const container = isContainer(n.type)}
    <li class="field">
      <div class="row">
        {#if container}
          <button type="button" class="twisty" aria-expanded={!n.collapsed} aria-label="{n.collapsed ? 'Expand' : 'Collapse'} {n.name || 'group'}"
            onclick={() => (n.collapsed = !n.collapsed)}>
            <ChevronRight size={14} class={["chev", !n.collapsed && "open"]} />
          </button>
        {:else}
          <span class="twisty-pad"></span>
        {/if}
        <div class="name">
          <TextInput size="sm" block value={n.name} placeholder={parent ? "name" : "field_name"}
            ariaLabel={parent ? `Field name in ${parent}` : "Field name"} oninput={(v) => { n.name = v; update(); }} />
        </div>
        <div class="type">
          <SelectDropdown value={n.type} options={typeOptions} onchange={(v) => setType(n, v)} title="Value type" />
        </div>
        <IconButton size="sm" ariaLabel="Labels on the page for {n.name || 'this field'}" ariaPressed={!!n.details}
          tone={n.labels.trim() ? "info" : undefined} title={n.labels.trim() ? `Labels: ${n.labels}` : "Add labels the page uses"}
          onclick={() => (n.details = !n.details)}><Tag size={14} /></IconButton>
        <IconButton size="sm" tone="danger" ariaLabel="Remove {n.name || 'field'}" onclick={() => { list.splice(i, 1); update(); }}><Trash2 size={14} /></IconButton>
      </div>
      {#if n.details || n.type === "list"}
        <div class="details">
          {#if n.type === "list"}
            <SelectDropdown value={n.elem} options={elemOptions} onchange={(v) => { n.elem = v; update(); }} title="Item type" />
          {/if}
          {#if n.details}
            <TextInput size="sm" block value={n.labels} placeholder={labelHint(n)} ariaLabel="Labels for {n.name || 'field'}"
              oninput={(v) => { n.labels = v; update(); }} />
          {/if}
        </div>
      {:else if n.labels.trim()}
        <button type="button" class="labels-line" onclick={() => (n.details = true)} title="Edit labels">
          <Tag size={11} /> {n.labels}
        </button>
      {/if}
      {#if container}
        {#if n.collapsed}
          <button type="button" class="summary" onclick={() => (n.collapsed = false)}>{summary(n)}</button>
        {:else}
          <ul class="children">
            {@render fieldList(n.children, n.name)}
            <li>
              <Button size="sm" surface="soft" onclick={() => add(n.children)}>
                <Plus size={14} /> {n.type === "table" ? "Add column" : "Add field"}
              </Button>
            </li>
          </ul>
        {/if}
      {/if}
    </li>
  {/each}
{/snippet}

<Disclosure bind:open title="Extraction schema">
  {#snippet meta()}
    {#if !check.ok}
      <span class="meta bad-meta">invalid JSON</span>
    {:else}
      <span class="muted meta">{shown ? `${shown} field${shown === 1 ? "" : "s"}` : "optional"}</span>
    {/if}
  {/snippet}
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div class="stack" onpaste={onPaste}>
    <div class="toolbar">
      <SegmentedControl ariaLabel="Schema editor" value={view} onchange={setView}
        options={[{ value: "builder", label: "Fields" }, { value: "json", label: "JSON" }]} />
      <span class="spacer"></span>
      <Button size="sm" surface="soft" onclick={pasteClipboard} title={'Paste a schema: a field map, {"fields": …} or JSON Schema'}>
        <ClipboardPaste size={14} /> Paste JSON
      </Button>
      <Button size="sm" surface="soft" tone="info" disabled={!suggestion} onclick={suggest}
        title={suggestion ? "Fill the schema from this document's key/values, sections and tables" : "Run OCR on a sample first"}>
        <Sparkles size={14} /> Suggest
      </Button>
    </div>

    {#if view === "builder"}
      {#if nodes.length}
        <div class="frame">
          <div class="frame-head">
            <span class="h">Field</span><span class="h">Type</span>
            {#if groups.length}
              <button type="button" class="bulk" onclick={() => collapseAll(nodes, anyOpen)}>
                {anyOpen ? "Collapse groups" : "Expand groups"}
              </button>
            {/if}
          </div>
          <ScrollBox label="Schema fields" class="fields-scroll">
            <ul class="tree">{@render fieldList(nodes, "")}</ul>
          </ScrollBox>
        </div>
      {:else}
        <p class="muted hint">No fields yet. Add them, or run OCR on a sample and click <b>Suggest</b>.</p>
      {/if}
      <div class="foot">
        <Button size="sm" surface="outline" onclick={() => add(nodes)}><Plus size={14} /> Add field</Button>
        <span class="muted hint"><b>group</b> nests (<code>bill_to.email</code>), <b>table rows</b> repeat, <Tag size={11} /> sets the labels to look for.</span>
      </div>
    {:else}
      <textarea class={["json", !check.ok && "bad"]} bind:value={schema} spellcheck="false" aria-invalid={!check.ok}
        aria-describedby="schema-check"
        placeholder={'{"invoice_number": "string", "bill_to": {"name": "string", "email": "email"}}'}></textarea>
      {#if check.message}
        <p id="schema-check" class={["check", check.ok ? "good" : "err"]} role="status">
          {#if check.ok}<CircleCheck size={13} />{:else}<CircleAlert size={13} />{/if}
          {check.message}
        </p>
      {/if}
      <p class="muted hint">Paste or type a field map (objects nest), <code>{'{"fields": {…}}'}</code>, or a JSON Schema with <code>properties</code>, <code>items</code> and <code>$ref</code> (as Pydantic and Zod emit).</p>
    {/if}
    {#if jsonError}<p class="err">{jsonError}</p>{/if}
  </div>
</Disclosure>

<style>
  .meta { font-size: var(--font-size-xs); }
  .bad-meta { color: var(--accent-red); }
  .toolbar { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .spacer { flex: 1; }
  .frame { border: 1px solid var(--border-default); border-radius: var(--radius-md); background: var(--bg-inset); overflow: hidden; }
  .frame-head {
    display: grid; grid-template-columns: 18px minmax(0, 1fr) minmax(0, 7.5rem) var(--control-height-sm, 24px) var(--control-height-sm, 24px);
    gap: var(--space-1); align-items: center; position: relative; min-height: 18px;
    padding: var(--space-1) var(--space-2); border-bottom: 1px solid var(--border-default);
  }
  .frame-head .h:first-child { grid-column: 2; }
  .h { font-size: var(--font-size-2xs); color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .bulk {
    position: absolute; right: var(--space-2); top: 50%; transform: translateY(-50%); padding: 0 var(--space-1); border: 0; background: none; font: inherit; font-size: var(--font-size-xs);
    color: var(--accent-blue); cursor: pointer; border-radius: var(--radius-sm); white-space: nowrap;
  }
  .bulk:hover { text-decoration: underline; }
  :global(.fields-scroll) { max-height: min(50vh, 540px); }
  ul { list-style: none; margin: 0; padding: 0; }
  .tree { display: flex; flex-direction: column; gap: var(--space-1); padding: var(--space-2); }
  .field { display: flex; flex-direction: column; gap: 2px; }
  .row { display: grid; grid-template-columns: 18px minmax(0, 1fr) minmax(0, 7.5rem) var(--control-height-sm, 24px) var(--control-height-sm, 24px); gap: var(--space-1); align-items: center; }
  .row :global(.kit-select-dropdown) { min-width: 0; }
  .name, .type { min-width: 0; }
  .twisty, .twisty-pad { width: 18px; height: 24px; }
  .twisty {
    display: grid; place-items: center; padding: 0; border: 0; background: none; color: var(--text-muted);
    border-radius: var(--radius-sm); cursor: pointer;
  }
  .twisty:hover { color: var(--text-primary); background: var(--bg-hover, var(--bg-inset)); }
  .twisty :global(.chev) { transition: transform 120ms ease; }
  .twisty :global(.chev.open) { transform: rotate(90deg); }
  .details { display: flex; gap: var(--space-1); margin-left: 22px; }
  .details > :global(*:last-child) { flex: 1; min-width: 0; }
  .labels-line, .summary {
    margin-left: 22px; padding: 0 var(--space-1); border: 0; background: none; font: inherit; text-align: left; cursor: pointer;
    font-size: var(--font-size-xs); color: var(--text-muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    display: flex; align-items: center; gap: 4px; border-radius: var(--radius-sm);
  }
  .labels-line:hover, .summary:hover { color: var(--text-primary); background: var(--bg-inset); }
  .children {
    display: flex; flex-direction: column; gap: var(--space-1);
    margin: 2px 0 var(--space-1) 8px; padding-left: 12px; border-left: 1.5px solid var(--border-default);
  }
  .foot { display: flex; align-items: center; gap: var(--space-2); flex-wrap: wrap; }
  .json {
    width: 100%; box-sizing: border-box; min-height: 140px; resize: vertical; font-family: var(--font-mono); font-size: var(--font-size-xs);
    background: var(--bg-inset); color: var(--text-primary); border: 1px solid var(--border-control, var(--border-default));
    border-radius: var(--radius-md); padding: var(--space-2);
  }
  .hint { font-size: var(--font-size-xs); margin: 0; }
  .hint :global(svg) { vertical-align: -1px; }
  .err { color: var(--accent-red); font-size: var(--font-size-xs); margin: 0; }
  .json.bad { border-color: var(--accent-red); }
  .check { display: flex; align-items: flex-start; gap: 4px; font-size: var(--font-size-xs); margin: 0; }
  .check :global(svg) { flex: none; margin-top: 2px; }
  .check.good { color: var(--accent-green, var(--text-muted)); }
</style>
