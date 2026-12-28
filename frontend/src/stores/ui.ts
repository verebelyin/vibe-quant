import { create } from "zustand";
import { persist } from "zustand/middleware";

type Theme = "dark" | "light" | "system";

interface UIStore {
  theme: Theme;
}

export const useUIStore = create<UIStore>()(
  persist(
    (): UIStore => ({
      theme: "dark",
    }),
    { name: "vibe-quant-ui" },
  ),
);
