import type { Page } from "@playwright/test";
import { readFileSync } from "node:fs";

const english = JSON.parse(readFileSync(new URL("../../locales/en.json", import.meta.url), "utf8"));
export const paletteIds = Object.keys(english.settings.palette_names);

export async function showPalette(page: Page, palette: string, theme: string) {
  await page.evaluate(async choice => {
    Object.assign(document.documentElement.dataset, choice);
    // Reduced motion still transitions fills. Wait for finite effects, ignoring looping indicators.
    const running = document.getAnimations().filter(animation =>
      animation.playState === "running" && Number.isFinite(animation.effect?.getComputedTiming().endTime)
    );
    await Promise.allSettled(running.map(animation => animation.finished));
  }, { palette, theme });
}

export const contrastRatio = (foreground: string, background: string) => {
  const luminance = (color: string) => {
    const channels = color.match(/[\d.]+/g)?.slice(0, 3).map(Number);
    if (!channels || channels.length !== 3) throw new Error(`Expected an RGB color, got ${color}`);
    const [red, green, blue] = channels.map(value => {
      const normalized = value / 255;
      return normalized <= 0.04045 ? normalized / 12.92 : ((normalized + 0.055) / 1.055) ** 2.4;
    });
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue;
  };
  const [lighter, darker] = [luminance(foreground), luminance(background)].sort((a, b) => b - a);
  return (lighter + 0.05) / (darker + 0.05);
};
