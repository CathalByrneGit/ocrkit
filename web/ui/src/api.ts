export interface Info {
  version: string;
  goonnx: string;
  kernel: string;
  pdf: string;
  embedded: boolean;
  offline: boolean;
  csv_kinds: string[];
  hub_url: string;
  settings: Settings;
  presets: Record<string, Partial<Settings>>;
  adapter_choices: Record<string, string[]>;
}

export interface Settings {
  max_side: number;
  thresh: number;
  box_thresh: number;
  unclip_ratio: number;
  min_confidence: number;
  dpi: number;
  review_below: number;
  // model input overrides; absent = auto
  rec_norm?: string;
  rec_color?: string;
  rec_resize?: string;
  words?: string;
  blank?: string;
  det_norm?: string;
  det_color?: string;
  // tables: absent = built-in layout, "pleias" = Pleias-OCR's structure model
  layout?: string;
}

export interface FieldSource {
  method: string;
  raw: string;
  page?: number;
  bbox?: Rect;
  line?: string;
  confidence: number;
  review?: boolean;
}

export interface Rect { x0: number; y0: number; x1: number; y1: number }
export interface Line { text: string; confidence: number; bbox: Rect }
export interface Page { width: number; height: number; preview: string; lines: Line[] }

export interface Extraction {
  fields?: Record<string, unknown>;
  sources?: Record<string, FieldSource>;
  key_values: { key: string; value: string; page: number }[] | null;
  entities: { type: string; text: string; normalized?: unknown; page: number }[] | null;
  tables: string[][][] | null;
}

export interface ProcessResult {
  name: string;
  elapsed_ms: number;
  markdown: string;
  text: string;
  json: string;
  extraction: Extraction;
  csv: Record<string, string>;
  pages: Page[];
  models: { det: string; rec: string; dict: string };
  model_info: ModelInfo;
  settings: Settings;
  suggested_schema: string;
  /** The document's row for batch output (see doc.Record). */
  record: unknown;
}

export interface Pack { Name: string; Covers: string; Status: string; SizeMB: number }
export interface HubFile { path: string; size: number; sha256?: string }
export interface ModelCheck { path: string; compatible: boolean; unsupported?: string[] }
export interface Installed { repo: string; revision: string; files: HubFile[]; models: ModelCheck[] | null }
export interface Choice {
  ref: string;
  repo: string;
  path: string;
  size: number;
  role: "det" | "rec" | "dict" | "";
  compatible: boolean;
  unsupported?: string[];
}
export interface ModelSet {
  id: string;
  name: string;
  kind: "pack" | "installed";
  repo?: string;
  url?: string;
  covers?: string;
  det: string;
  rec: string;
  dict?: string;
  config?: string;
  det_note?: string;
  size: number;
  ready: boolean;
  compatible: boolean;
  problems?: string[];
}
export interface ModelInfo {
  det: { input: string; norm: string; color: string };
  rec: {
    input: string; output: string; vocab: string; chars: number; blank: string; norm: string; color: string;
    words: boolean; softmax: boolean; resize: string; calibrated?: string;
  };
}
export interface KnownModel { repo: string; kind: "recognizer" | "detector" | "layout"; size_mb: number; score: string; note?: string; patterns?: string[] }
export interface ModelsResponse {
  packs: Pack[]; installed: Installed[] | null; choices: Choice[] | null; sets: ModelSet[] | null; dir: string;
  known: KnownModel[] | null; known_checked: string;
}

export interface HubModel {
  id: string;
  downloads: number;
  likes: number;
  tags: string[] | null;
  pipeline_tag: string;
  lastModified: string;
  url: string;
  used_storage: number;
}
export interface RepoFiles { revision: string; files: HubFile[]; url: string }

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(path, init);
  const body = await r.json().catch(() => ({ error: r.statusText }));
  if (!r.ok) throw new Error(body.error || r.statusText);
  return body as T;
}

export const postJSON = <T>(path: string, body: unknown) =>
  api<T>(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export function mb(bytes: number): string {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  return bytes >= 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

/** Chip tone for a 0-1 confidence against the review threshold. */
export function confTone(c: number, review: number): "success" | "warning" | "danger" {
  return c >= review ? "success" : c >= review * 0.75 ? "warning" : "danger";
}

export function compact(n: number): string {
  return new Intl.NumberFormat(undefined, { notation: "compact" }).format(n);
}

/** Repo-relative paths the language packs use, per repo: these files are
 * the packs' own, not something the user installed. */
export function packFiles(m: ModelsResponse | null): Map<string, Set<string>> {
  const out = new Map<string, Set<string>>();
  for (const s of m?.sets ?? []) {
    if (s.kind !== "pack" || !s.repo) continue;
    const own = out.get(s.repo) ?? new Set<string>();
    for (const ref of [s.det, s.rec, s.dict]) {
      const pre = `hf:${s.repo}/`;
      if (ref?.startsWith(pre)) own.add(ref.slice(pre.length));
    }
    out.set(s.repo, own);
  }
  return out;
}

/** What a file is for, guessed from its name (mirrors models.Role). */
export function fileRole(p: string): "det" | "rec" | "dict" | "" {
  const base = p.split("/").pop() ?? p;
  if (p.endsWith(".txt")) return /dict|charset|keys|vocab|alphabet/i.test(base) || p.includes("languages/") ? "dict" : "";
  if (!p.endsWith(".onnx")) return "";
  if (/(^|[^a-z])(det|detect|detection|dbnet|db)([^a-z]|$)/i.test(p)) return "det";
  if (/(^|[^a-z])(rec|recog|recognition|ctc|svtr|crnn)([^a-z]|$)/i.test(p)) return "rec";
  return "";
}

export const roleName = { det: "finds text lines", rec: "reads text", dict: "character list" } as const;
