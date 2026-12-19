<script lang="ts">
  import { Button, Checkbox, Disclosure, NumberInput, SegmentedControl } from "@kenn-io/kit-ui";
  import type { Settings } from "./api";

  interface Props {
    settings: Settings;
    defaults: Settings;
    presets: Record<string, Partial<Settings>>;
    mdy: boolean;
    open?: boolean;
  }
  let { settings = $bindable(), defaults, presets, mdy = $bindable(), open = $bindable(false) }: Props = $props();

  const presetOf = (name: string): Settings => ({ ...defaults, ...(presets[name] ?? {}) });
  const same = (a: Settings, b: Settings) => (Object.keys(a) as (keyof Settings)[]).every((k) => a[k] === b[k]);
  const preset = $derived(["fast", "balanced", "accurate"].find((p) => same(settings, presetOf(p))) ?? "custom");
  const changed = $derived((Object.keys(defaults) as (keyof Settings)[]).filter((k) => settings[k] !== defaults[k]).length);

  type Knob = { key: keyof Settings; label: string; help: string; min: number; max: number; step: number };
  const detection: Knob[] = [
    { key: "max_side", label: "Detector size", help: "Longest side fed to the text detector, in pixels. Raise for small print on large pages; lower is faster.", min: 320, max: 4096, step: 32 },
    { key: "thresh", label: "Pixel threshold", help: "Text-probability cut-off for the detection map. Lower finds faint text.", min: 0.05, max: 0.95, step: 0.05 },
    { key: "box_thresh", label: "Box threshold", help: "Minimum mean score of a detected box. Lower keeps more, noisier boxes.", min: 0.05, max: 0.95, step: 0.05 },
    { key: "unclip_ratio", label: "Box expansion", help: "How far boxes grow before cropping. Raise if edge characters (., ,) go missing.", min: 1, max: 4, step: 0.1 },
  ];
  const recognition: Knob[] = [
    { key: "min_confidence", label: "Min line confidence", help: "Lines the recogniser is less sure of are dropped.", min: 0, max: 0.99, step: 0.05 },
    { key: "dpi", label: "PDF resolution (DPI)", help: "Resolution PDF pages are rendered at before OCR.", min: 72, max: 600, step: 25 },
    { key: "review_below", label: "Review below", help: "Extracted fields under this confidence are flagged for review.", min: 0.1, max: 0.99, step: 0.05 },
  ];

  function set(key: keyof Settings, v: number | null) {
    if (v !== null && Number.isFinite(v)) settings = { ...settings, [key]: v };
  }
</script>

<Disclosure bind:open title="Advanced settings">
  {#snippet meta()}
    <span class="muted meta">{preset === "custom" ? `${changed} changed` : preset}</span>
  {/snippet}
  <div class="stack">
    <div class="row">
      <SegmentedControl
        ariaLabel="Preset"
        block
        value={preset}
        onchange={(v) => v !== "custom" && (settings = presetOf(v))}
        options={[
          { value: "fast", label: "Fast", title: "Smaller detector input, 150 DPI" },
          { value: "balanced", label: "Balanced", title: "Defaults" },
          { value: "accurate", label: "Accurate", title: "Larger detector input, 300 DPI, keeps fainter text" },
          { value: "custom", label: "Custom", disabled: preset !== "custom" },
        ]}
      />
    </div>

    {#each [["Detection", detection], ["Recognition & extraction", recognition]] as [title, knobs]}
      <h4 class="group">{title}</h4>
      <div class="grid">
        {#each knobs as Knob[] as k}
          <label class="knob" title={k.help}>
            <span class="name">{k.label}{#if settings[k.key] !== defaults[k.key]}<span class="dot" aria-label="changed"></span>{/if}</span>
            <NumberInput size="sm" block value={settings[k.key]} min={k.min} max={k.max} step={k.step} ariaLabel={k.label} onchange={(v) => set(k.key, v)} />
            <span class="help">{k.help}</span>
          </label>
        {/each}
      </div>
    {/each}

    <div class="row">
      <Checkbox bind:checked={mdy} label="US dates (month/day)" />
      <span class="spacer"></span>
      <Button size="sm" surface="soft" disabled={!changed} onclick={() => (settings = { ...defaults })}>Reset</Button>
    </div>
  </div>
</Disclosure>

<style>
  .meta { font-size: var(--font-size-xs); text-transform: capitalize; }
  .group { margin: var(--space-1) 0 0; font-size: var(--font-size-xs); font-weight: 600; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: var(--space-3); }
  .knob { display: flex; flex-direction: column; gap: 4px; min-width: 0; }
  .name { font-size: var(--font-size-sm); font-weight: 500; display: inline-flex; align-items: center; gap: 6px; }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--accent-blue); }
  .help { font-size: var(--font-size-2xs); color: var(--text-muted); line-height: 1.35; }
</style>
