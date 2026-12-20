<script lang="ts">
  import { Button, Checkbox, Disclosure, NumberInput, SegmentedControl, SelectDropdown } from "@kenn-io/kit-ui";
  import type { Settings } from "./api";

  interface Props {
    settings: Settings;
    defaults: Settings;
    presets: Record<string, Partial<Settings>>;
    mdy: boolean;
    open?: boolean;
    choices?: Record<string, string[]>;
  }
  let { settings = $bindable(), defaults, presets, mdy = $bindable(), open = $bindable(false), choices = {} }: Props = $props();

  // The table layout is its own choice: presets keep it and ignore it.
  const presetOf = (name: string): Settings => ({ ...defaults, ...(presets[name] ?? {}), layout: settings.layout });
  const same = (a: Settings, b: Settings) =>
    [...new Set([...Object.keys(a), ...Object.keys(b)])].filter((k) => k !== "layout").every((k) => (a[k as keyof Settings] || undefined) === (b[k as keyof Settings] || undefined));
  const preset = $derived(["fast", "balanced", "accurate"].find((p) => same(settings, presetOf(p))) ?? "custom");
  type Pick = { key: keyof Settings; label: string; help: string };
  const modelInput: Pick[] = [
    { key: "rec_norm", label: "Normalisation", help: "Pixel scaling the recogniser was trained with. Auto: the model's config, the PaddleOCR convention, or a calibration read." },
    { key: "rec_color", label: "Colour", help: "Channel order the recogniser expects (grayscale models are detected)." },
    { key: "rec_resize", label: "Resize", help: "Fixed-width models: keep the aspect ratio and pad, or stretch to fill." },
    { key: "words", label: "Word by word", help: "Split lines into words before reading. Auto: when the model has no space character." },
    { key: "blank", label: "CTC blank", help: "Which output class means \"no character\". Auto: probed on a blank image." },
    { key: "det_norm", label: "Detector normalisation", help: "Pixel scaling for the text detector." },
    { key: "det_color", label: "Detector colour", help: "Channel order for the text detector." },
  ];
  const changedInput = $derived(modelInput.filter((p) => settings[p.key]).length);
  const changed = $derived((Object.keys(defaults) as (keyof Settings)[]).filter((k) => settings[k] !== defaults[k]).length + changedInput + (settings.layout ? 1 : 0));
  const tablesHelp = "Pleias rebuilds tables with a structure model: better on wrapped cells and spanning headers, a little slower. Install PleIAs/Pleias-OCR (rel2.onnx and rel2_gemb.npy) first.";
  function pick(key: keyof Settings, v: string) {
    const next = { ...settings } as Record<string, unknown>;
    if (v === "auto") delete next[key];
    else next[key] = v;
    settings = next as unknown as Settings;
  }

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
            <NumberInput size="sm" block value={settings[k.key] as number} min={k.min} max={k.max} step={k.step} ariaLabel={k.label} onchange={(v) => set(k.key, v)} />
            <span class="help">{k.help}</span>
          </label>
        {/each}
      </div>
    {/each}

    <h4 class="group">Tables</h4>
    <label class="knob" title={tablesHelp}>
      <span class="name">Find tables with{#if settings.layout}<span class="dot" aria-label="changed"></span>{/if}</span>
      <SelectDropdown value={settings.layout || "builtin"} title={tablesHelp}
        options={[{ value: "builtin", label: "Built-in layout" }, { value: "pleias", label: "Pleias model" }]}
        onchange={(v) => pick("layout", v === "builtin" ? "auto" : v)} />
      <span class="help">{tablesHelp}</span>
    </label>

    <Disclosure title="Model input" open={changedInput > 0}>
      {#snippet meta()}<span class="muted meta">{changedInput ? `${changedInput} overridden` : "auto"}</span>{/snippet}
      <p class="help">How images are fed to the models. Auto reads the model's shapes, config and metadata; override when a model reads poorly.</p>
      <div class="grid">
        {#each modelInput as p}
          <label class="knob" title={p.help}>
            <span class="name">{p.label}{#if settings[p.key]}<span class="dot" aria-label="changed"></span>{/if}</span>
            <SelectDropdown value={(settings[p.key] as string) || "auto"} options={(choices[p.key] ?? ["auto"]).map((c) => ({ value: c, label: c }))}
              onchange={(v) => pick(p.key, v)} title={p.help} />
            <span class="help">{p.help}</span>
          </label>
        {/each}
      </div>
    </Disclosure>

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
