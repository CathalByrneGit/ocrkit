<script lang="ts">
  import { Chip, Disclosure, SelectDropdown } from "@kenn-io/kit-ui";
  import type { Choice, ModelInfo, ModelSet, ModelsResponse } from "./api";
  import { mb } from "./api";

  interface Props {
    models: ModelsResponse | null;
    model: string;
    det: string;
    rec: string;
    dict: string;
    info?: ModelInfo | null;
  }
  let { models, model = $bindable(), det = $bindable(), rec = $bindable(), dict = $bindable(), info = null }: Props = $props();

  const sets = $derived(models?.sets ?? []);
  const current = $derived(sets.find((s) => s.id === model));
  const choices = $derived(models?.choices ?? []);
  let overrides = $state(false);
  $effect(() => {
    if (det || rec || dict) overrides = true;
  });

  const tail = (ref: string, n = 2) => ref.replace(/^hf:/, "").split("/").slice(-n).join("/");
  function label(s: ModelSet): string {
    if (s.kind === "pack") return s.ready ? `${s.name} · ${s.covers}` : `${s.name} · ${s.covers} — downloads ${mb(s.size)}`;
    return `${s.name} · ${mb(s.size)}${s.compatible ? "" : " · unsupported"}`;
  }
  const options = $derived(
    sets.map((s) => ({
      value: s.id,
      label: (s.kind === "pack" ? "Language pack: " : "Installed: ") + label(s),
      triggerLabel: s.kind === "pack" ? s.name : s.name.split("/").pop()!,
      disabled: !s.compatible,
      indicator: !s.compatible
        ? { tone: "danger" as const, title: (s.problems ?? []).join("; ") }
        : s.problems?.length
          ? { tone: "warning" as const, title: s.problems.join("; ") }
          : s.ready
            ? { tone: "success" as const, title: "ready" }
            : undefined,
    })),
  );

  // Per-part overrides: files whose role matches come first.
  function slot(role: "det" | "rec" | "dict") {
    const ext = role === "dict" ? ".txt" : ".onnx";
    const list = choices.filter((c) => c.path.endsWith(ext)).sort((a, b) => Number(b.role === role) - Number(a.role === role));
    const own = current ? (role === "det" ? current.det : role === "rec" ? current.rec : current.dict || current.config || "") : "";
    return [
      { value: "", label: own ? `The model's own (${tail(own)})` : "The model's own", triggerLabel: own ? `${tail(own, 1)} (model's own)` : "model's own" },
      ...list.map((c: Choice) => ({
        value: c.ref,
        label: `${c.repo} / ${c.path} · ${mb(c.size)}${c.compatible ? "" : " · unsupported ops"}`,
        triggerLabel: tail(c.path),
        disabled: !c.compatible,
        indicator: c.role === role ? { tone: "success" as const, title: `looks like a ${role} file` } : undefined,
      })),
    ];
  }
</script>

<div class="stack">
  <div class="row">
    <span class="muted label">Model</span>
    <span class="spacer"></span>
    {#if current?.url}<a class="muted link" href={current.url} target="_blank" rel="noreferrer">{current.repo}</a>{/if}
  </div>
  <SelectDropdown value={model} {options} onchange={(v) => (model = v)} title="OCR model: a language pack, or a model installed from Hugging Face" />
  {#if current && current.kind !== "pack"}
    <p class="muted hint">
      {current.det_note}{current.dict ? ` · characters from ${tail(current.dict, 1)}` : current.config ? ` · characters from ${tail(current.config, 1)}` : " · characters from the model's metadata"}.
      Input layout, scaling and the CTC blank are detected when it loads.
    </p>
    {#each current.problems ?? [] as p}<p class="warn hint">{p}</p>{/each}
  {/if}

  <Disclosure bind:open={overrides} title="Override parts">
    {#snippet meta()}<span class="muted hint">{det || rec || dict ? "custom" : "optional"}</span>{/snippet}
    <div class="slots">
      <span class="slot">Detection</span>
      <SelectDropdown value={det} options={slot("det")} onchange={(v) => (det = v)} title="Text detection model" />
      <span class="slot">Recognition</span>
      <SelectDropdown value={rec} options={slot("rec")} onchange={(v) => (rec = v)} title="Text recognition model (CTC)" />
      <span class="slot">Characters</span>
      <SelectDropdown value={dict} options={slot("dict")} onchange={(v) => (dict = v)} title="Character list for the recognition model" />
    </div>
    <p class="muted hint">Swap one part, e.g. a different detector, or the character list for a model that ships without one.</p>
  </Disclosure>

  {#if info}
    <div class="used" title="How the last run fed and read the recogniser">
      <Chip size="xs" tone="muted" uppercase={false}>{info.rec.input}</Chip>
      <Chip size="xs" tone="muted" uppercase={false}>{info.rec.output}</Chip>
      <Chip size="xs" tone="muted" uppercase={false}>{info.rec.chars} chars · {info.rec.vocab}</Chip>
      <Chip size="xs" tone="muted" uppercase={false}>{info.rec.norm} · {info.rec.color}{info.rec.words ? " · word by word" : ""}</Chip>
      {#if info.rec.calibrated}<Chip size="xs" tone="info" uppercase={false} title="chosen by reading rendered test words">calibrated {info.rec.calibrated.replace(/ \(.*/, "")}</Chip>{/if}
    </div>
  {/if}
</div>

<style>
  .label { font-size: var(--font-size-sm); }
  .link { font-size: var(--font-size-xs); }
  .slots { display: grid; grid-template-columns: auto 1fr; gap: var(--space-2) var(--space-3); align-items: center; }
  .slot { font-size: var(--font-size-sm); color: var(--text-secondary); }
  .slots :global(.kit-select-dropdown) { min-width: 0; }
  .hint { font-size: var(--font-size-xs); margin: 0; }
  .warn { color: var(--accent-amber); }
  .used { display: flex; flex-wrap: wrap; gap: 4px; }
</style>
