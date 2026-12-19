<script lang="ts">
  import { Chip, Notice, SegmentedControl, SelectDropdown } from "@kenn-io/kit-ui";
  import type { Choice, ModelsResponse } from "./api";
  import { mb } from "./api";

  interface Props {
    models: ModelsResponse | null;
    lang: string;
    det: string;
    rec: string;
    dict: string;
    used?: { det: string; rec: string; dict: string } | null;
  }
  let { models, lang = $bindable(), det = $bindable(), rec = $bindable(), dict = $bindable(), used = null }: Props = $props();

  let mode = $state<"pack" | "custom">(det || rec || dict ? "custom" : "pack");

  const choices = $derived(models?.choices ?? []);
  const langOptions = $derived(
    (models?.packs ?? []).map((p) => ({
      value: p.Name,
      label: p.Status ? `${p.Name} · ${p.Covers}` : `${p.Name} — downloads ${p.SizeMB.toFixed(0)} MB`,
      triggerLabel: p.Name,
      indicator: p.Status ? { tone: "success" as const, title: "downloaded" } : undefined,
    })),
  );

  // Files whose role matches come first; anything of the right kind is allowed.
  function options(role: "det" | "rec" | "dict", fallback: string) {
    const ext = role === "dict" ? ".txt" : ".onnx";
    const list = choices.filter((c) => c.path.endsWith(ext)).sort((a, b) => Number(b.role === role) - Number(a.role === role));
    return [
      { value: "", label: `From ${lang} pack`, triggerLabel: `${fallback} (pack)` },
      ...list.map((c: Choice) => ({
        value: c.ref,
        label: `${c.repo} / ${c.path} · ${mb(c.size)}${c.compatible ? "" : " · unsupported ops"}`,
        triggerLabel: c.path.split("/").slice(-2).join("/"),
        disabled: !c.compatible,
        indicator: c.role === role ? { tone: "success" as const, title: `looks like a ${role} file` } : undefined,
      })),
    ];
  }

  function setMode(m: string) {
    mode = m as "pack" | "custom";
    if (mode === "pack") det = rec = dict = "";
  }
  const short = (ref: string) => ref.replace(/^hf:/, "");
</script>

<div class="stack">
  <div class="row">
    <span class="muted label">Models</span>
    <span class="spacer"></span>
    <SegmentedControl ariaLabel="Model source" value={mode} onchange={setMode}
      options={[{ value: "pack", label: "Language pack" }, { value: "custom", label: "Pick models" }]} />
  </div>
  <SelectDropdown value={lang} options={langOptions} onchange={(v) => (lang = v)} title="OCR language pack" />
  {#if mode === "custom"}
    <div class="slots">
      <span class="slot">Detection</span>
      <SelectDropdown value={det} options={options("det", "det.onnx")} onchange={(v) => (det = v)} title="Text detection model (DBNet)" />
      <span class="slot">Recognition</span>
      <SelectDropdown value={rec} options={options("rec", "rec.onnx")} onchange={(v) => (rec = v)} title="Text recognition model (CTC)" />
      <span class="slot">Dictionary</span>
      <SelectDropdown value={dict} options={options("dict", "dict.txt")} onchange={(v) => (dict = v)} title="Character dictionary for the recognition model" />
    </div>
    {#if !choices.length}
      <Notice tone="info" variant="inline" message="Install ONNX models from the Hugging Face tab to pick them here." />
    {:else}
      <p class="muted hint">A recognition model needs the dictionary it was trained with. Models must be PaddleOCR-style DBNet and CTC.</p>
    {/if}
  {/if}
  {#if used}
    <div class="used">
      <Chip size="xs" tone="muted" uppercase={false} title={used.det}>det {short(used.det).split("/").pop()}</Chip>
      <Chip size="xs" tone="muted" uppercase={false} title={used.rec}>rec {short(used.rec).split("/").slice(-2).join("/")}</Chip>
      <Chip size="xs" tone="muted" uppercase={false} title={used.dict}>dict {short(used.dict).split("/").pop()}</Chip>
    </div>
  {/if}
</div>

<style>
  .label { font-size: var(--font-size-sm); }
  .slots { display: grid; grid-template-columns: auto 1fr; gap: var(--space-2) var(--space-3); align-items: center; }
  .slot { font-size: var(--font-size-sm); color: var(--text-secondary); }
  .slots :global(.kit-select-dropdown) { min-width: 0; }
  .hint { font-size: var(--font-size-xs); margin: 0; }
  .used { display: flex; flex-wrap: wrap; gap: 4px; }
</style>
