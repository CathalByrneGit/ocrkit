<script lang="ts">
  import type { Page, Rect } from "./api";

  // A crop of the page region a value was read from, cut from the preview
  // image with CSS so no extra request is made.
  interface Props { page: Page; box: Rect; height?: number; maxWidth?: number; label?: string }
  let { page, box, height = 26, maxWidth = 260, label = "Where the value was read" }: Props = $props();

  const pad = 3;
  const crop = $derived.by(() => {
    const x0 = Math.max(0, box.x0 - pad), y0 = Math.max(0, box.y0 - pad);
    const x1 = Math.min(page.width, box.x1 + pad), y1 = Math.min(page.height, box.y1 + pad);
    const s = Math.min(height / (y1 - y0), maxWidth / (x1 - x0));
    return { w: (x1 - x0) * s, h: (y1 - y0) * s, bw: page.width * s, bh: page.height * s, bx: -x0 * s, by: -y0 * s };
  });
</script>

<span
  class="crop"
  role="img"
  aria-label={label}
  style:width="{crop.w}px"
  style:height="{crop.h}px"
  style:background-image="url({page.preview})"
  style:background-size="{crop.bw}px {crop.bh}px"
  style:background-position="{crop.bx}px {crop.by}px"
></span>

<style>
  .crop {
    display: block; margin-top: 4px; background-repeat: no-repeat; border-radius: var(--radius-sm);
    outline: 1px solid var(--border-muted); background-color: #fff; opacity: .9;
  }
</style>
