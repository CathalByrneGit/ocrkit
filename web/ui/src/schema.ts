// Schema tree used by the builder. Mirrors the server's parser (doc/schema.go):
// shorthand maps, {"fields": …}, and JSON Schema with properties, items and $ref.

export type Kind = "object" | "table" | "list";
export type FieldNode = {
  name: string;
  type: string; // scalar type, or "object" | "table" (array of objects) | "list" (array of scalars)
  labels: string;
  elem: string; // list element type
  children: FieldNode[];
};

export const scalarTypes = ["string", "number", "integer", "money", "date", "email", "phone", "url", "boolean"];
export const containerTypes: { value: Kind; label: string }[] = [
  { value: "object", label: "group (nested)" },
  { value: "table", label: "table rows" },
  { value: "list", label: "list" },
];

export const isContainer = (t: string) => t === "object" || t === "table";

export function newNode(type = "string"): FieldNode {
  return { name: "", type, labels: "", elem: "string", children: [] };
}

const keywords = new Set([
  "type", "properties", "items", "format", "description", "labels", "aliases", "x-labels", "pattern", "enum", "required",
  "title", "default", "$ref", "allOf", "anyOf", "oneOf", "examples", "minimum", "maximum", "minLength", "maxLength",
  "additionalProperties", "nullable", "const", "minItems", "maxItems", "$schema", "$defs", "definitions", "$id",
]);
const typeNames = new Set([...scalarTypes, "object", "array", "table", "list"]);

type Json = Record<string, unknown>;

function isDefinition(m: Json): boolean {
  const keys = Object.keys(m);
  if (!keys.every((k) => keywords.has(k))) return false;
  if (!("type" in m || "properties" in m || "items" in m || "$ref" in m || "anyOf" in m || "oneOf" in m || "allOf" in m)) {
    // {"title": "string"} is a nested object whose field is called title
    return !(keys.length > 0 && keys.every((k) => typeof m[k] === "string" && typeNames.has(m[k] as string)));
  }
  return true;
}

function normType(t: string): string {
  return ({ table: "array", list: "array", float: "number", decimal: "number", int: "integer", bool: "boolean", datetime: "date", "date-time": "date" } as Record<string, string>)[t] ?? t;
}

/** Parse any accepted schema text into a tree. Returns null on invalid JSON. */
export function parseSchema(text: string): FieldNode[] | null {
  if (!text.trim()) return [];
  let root: Json;
  try {
    root = JSON.parse(text);
  } catch {
    return null;
  }
  if (!root || typeof root !== "object" || Array.isArray(root)) return null;
  const defs: Record<string, unknown> = {};
  for (const k of ["$defs", "definitions"]) {
    for (const [n, d] of Object.entries((root[k] ?? {}) as Json)) defs[`#/${k}/${n}`] = d;
  }
  let depth = 0;

  const fieldMap = (m: Json): FieldNode[] =>
    Object.entries(m)
      .filter(([k]) => !["$schema", "$defs", "definitions", "$id"].includes(k))
      .map(([k, v]) => field(k, v));

  const resolve = (v: unknown): Json => {
    let m = (v ?? {}) as Json;
    for (let i = 0; i < 16 && typeof m.$ref === "string" && defs[m.$ref]; i++) {
      const { $ref, ...rest } = m;
      m = { ...(defs[$ref as string] as Json), ...rest };
    }
    for (const k of ["anyOf", "oneOf", "allOf"]) {
      const alts = m[k] as Json[] | undefined;
      if (Array.isArray(alts)) {
        const alt = alts.find((a) => a?.type !== "null");
        if (alt) {
          const { [k]: _, ...rest } = m;
          m = { ...resolve(alt), ...rest };
        }
      }
    }
    return m;
  };

  const scalar = (m: Json): string => {
    let t = m.type;
    if (Array.isArray(t)) t = t.find((x) => x !== "null");
    let type = normType(typeof t === "string" ? t : "string");
    const fmt = { date: "date", "date-time": "date", email: "email", uri: "url", url: "url", phone: "phone", money: "money", currency: "money" }[m.format as string];
    if (fmt) type = fmt;
    return type;
  };

  function field(name: string, v: unknown): FieldNode {
    const n = newNode();
    n.name = name;
    if (typeof v === "string") {
      const t = normType(v);
      n.type = t === "array" ? "table" : t;
      return n;
    }
    if (++depth > 32) throw new Error("schema nested too deeply");
    try {
      let m = (v ?? {}) as Json;
      if (!isDefinition(m)) {
        n.type = "object";
        n.children = fieldMap(m);
        return n;
      }
      m = resolve(m);
      const labels = [...((m.labels ?? m.aliases ?? m["x-labels"] ?? []) as string[])];
      n.labels = labels.join(", ");
      if (m.properties || m.type === "object") {
        n.type = "object";
        n.children = fieldMap((m.properties ?? {}) as Json);
        return n;
      }
      if (m.items !== undefined || m.type === "array" || m.type === "table" || m.type === "list") {
        const items = m.items;
        if (typeof items === "string") {
          n.type = "list";
          n.elem = normType(items);
          return n;
        }
        if (items && typeof items === "object") {
          const im = items as Json;
          if (!isDefinition(im)) {
            n.type = "table";
            n.children = fieldMap(im);
            return n;
          }
          const r = resolve(im);
          if (r.properties || r.type === "object") {
            n.type = "table";
            n.children = fieldMap((r.properties ?? {}) as Json);
            return n;
          }
          n.type = "list";
          n.elem = scalar(r);
          return n;
        }
        n.type = "table"; // untyped: rows keyed by the table's headers
        return n;
      }
      n.type = scalar(m);
      return n;
    } finally {
      depth--;
    }
  }

  try {
    if (root.properties) return fieldMap(resolve(root).properties as Json);
    if (root.fields) return fieldMap(root.fields as Json);
    return fieldMap(root);
  } catch {
    return null;
  }
}

function toJSON(n: FieldNode): Json {
  const f: Json = {};
  const labels = n.labels.split(",").map((s) => s.trim()).filter(Boolean);
  const props = () => Object.fromEntries(n.children.filter((c) => c.name.trim()).map((c) => [c.name.trim(), toJSON(c)]));
  switch (n.type) {
    case "object":
      f.type = "object";
      if (labels.length) f.labels = labels;
      f.properties = props();
      break;
    case "table":
      f.type = "array";
      if (labels.length) f.labels = labels;
      if (n.children.length) f.items = { type: "object", properties: props() };
      break;
    case "list":
      f.type = "array";
      if (labels.length) f.labels = labels;
      f.items = { type: n.elem || "string" };
      break;
    default:
      f.type = n.type;
      if (labels.length) f.labels = labels;
  }
  return f;
}

/** Serialise the tree as {"fields": {...}}; "" when empty. */
export function serialiseSchema(nodes: FieldNode[]): string {
  const fields = Object.fromEntries(nodes.filter((n) => n.name.trim()).map((n) => [n.name.trim(), toJSON(n)]));
  return Object.keys(fields).length ? JSON.stringify({ fields }, null, 2) : "";
}

/** Number of named leaf fields, for the "N fields" summary. */
export function countLeaves(nodes: FieldNode[]): number {
  return nodes.reduce((n, f) => n + (f.name.trim() ? (isContainer(f.type) && f.children.length ? countLeaves(f.children) : 1) : 0), 0);
}

/** Flatten nested objects into dotted paths: {a: {b: 1}} → [["a.b", 1]]. Arrays stay whole. */
export function flattenObjects(v: Record<string, unknown>, prefix = ""): [string, unknown][] {
  const out: [string, unknown][] = [];
  for (const [k, x] of Object.entries(v)) {
    const p = prefix ? `${prefix}.${k}` : k;
    if (x && typeof x === "object" && !Array.isArray(x)) out.push(...flattenObjects(x as Record<string, unknown>, p));
    else out.push([p, x]);
  }
  return out;
}
