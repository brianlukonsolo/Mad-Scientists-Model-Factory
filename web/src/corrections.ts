import { create } from "zustand";
import { api, fmt, type Correction } from "./api";
import { useStore } from "./store";

/** Label fixes waiting to be saved. The Data and Errors tabs share them, so they survive switching tabs. */
interface Corrections {
  datasetId: string | null;
  target: string | null;
  changes: Record<string, Correction>;
  busy: boolean;
  put: (datasetId: string, target: string, c: Correction) => void;
  undo: (split: string, row: number) => void;
  clear: () => void;
  save: () => Promise<void>;
}
const key = (split: string, row: number) => `${split}:${row}`;

export const useCorrections = create<Corrections>((set, get) => ({
  datasetId: null, target: null, changes: {}, busy: false,
  put: (datasetId, target, c) => set((s) => {
    const fresh = s.datasetId !== datasetId || s.target !== target;
    return { datasetId, target, changes: { ...(fresh ? {} : s.changes), [key(c.split, c.row)]: c } };
  }),
  undo: (split, row) => set((s) => {
    const changes = { ...s.changes };
    delete changes[key(split, row)];
    return { changes };
  }),
  clear: () => set({ changes: {} }),
  save: async () => {
    const { datasetId, target, changes } = get();
    const list = Object.values(changes);
    if (!datasetId || !target || !list.length) return;
    const { notify, config, useDataset, refreshDatasets } = useStore.getState();
    set({ busy: true });
    try {
      const made = await api.correct(datasetId, list, target);
      set({ changes: {} });
      if (config?.dataset_id === datasetId) {
        useDataset(await api.dataset(made.id));
        notify(`Saved ${fmt(list.length)} corrections as ${made.id}, and this pipeline now uses it. Train again to see the effect.`);
      } else {
        await refreshDatasets();
        notify(`Saved ${fmt(list.length)} corrections as ${made.id}.`);
      }
    } catch (e) { notify((e as Error).message, "error"); }
    set({ busy: false });
  },
}));
export const findChange = (changes: Record<string, Correction>, split: string, row: number): Correction | undefined => changes[key(split, row)];
