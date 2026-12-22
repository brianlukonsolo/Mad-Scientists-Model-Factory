/** Three-way merge of pipeline settings, so a person and an agent can edit at the same time. */

type Plain = Record<string, unknown>;
const isPlain = (v: unknown): v is Plain => typeof v === "object" && v !== null && !Array.isArray(v);
export const same = (a: unknown, b: unknown): boolean => {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((x, i) => same(x, b[i]));
  if (isPlain(a) && isPlain(b)) {
    const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
    return [...keys].every((k) => same(a[k], b[k]));
  }
  return false;
};

/** Keep my changes and theirs. `clashes` lists settings both sides changed to different values; those take my value. */
export function merge3<T>(base: T, mine: T, theirs: T, path = ""): { merged: T; clashes: string[] } {
  if (same(mine, base)) return { merged: theirs, clashes: [] };
  if (same(theirs, base) || same(mine, theirs)) return { merged: mine, clashes: [] };
  if (isPlain(base) && isPlain(mine) && isPlain(theirs)) {
    const merged: Plain = {}, clashes: string[] = [];
    for (const k of new Set([...Object.keys(theirs), ...Object.keys(mine)])) {
      const r = merge3((base as Plain)[k], (mine as Plain)[k], (theirs as Plain)[k], path ? `${path}.${k}` : k);
      merged[k] = r.merged;
      clashes.push(...r.clashes);
    }
    return { merged: merged as T, clashes };
  }
  return { merged: mine, clashes: [path] };
}
