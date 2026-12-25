import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { PALETTES } from "@/lib/state/appearance";

// Read the real cascade, including semantic aliases, without keeping a second
// table of colours in sync with the shipped stylesheets.
const sheet = document.createElement("style");
sheet.textContent = ["public/palettes.css", "src/styles/tokens.css"]
  .map(path => readFileSync(resolve(process.cwd(), path), "utf8")).join("\n");
document.head.append(sheet);

function colorsFor(palette: string, mode: string) {
  const root = document.documentElement;
  root.dataset.palette = palette;
  root.dataset.theme = mode;
  const css = getComputedStyle(root);
  expect(css.getPropertyValue("--palette-id").trim()).toBe(palette);
  function color(role: string): string {
    const value = css.getPropertyValue("--color-" + role).trim();
    const alias = value.match(/^var\(--color-(.+)\)$/);
    if (alias) return color(alias[1]);
    if (!/^#[a-f0-9]{6}$|^rgba\(/i.test(value)) throw new Error(`Invalid ${role}: ${value}`);
    return value;
  }
  return color;
}

const luminance = (hex: string) => {
  const channel = (start: number) => {
    const value = Number.parseInt(hex.slice(start, start + 2), 16) / 255;
    return value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4;
  };
  return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5);
};

const contrast = (first: string, second: string) => {
  const [lighter, darker] = [luminance(first), luminance(second)].sort((a, b) => b - a);
  return (lighter + 0.05) / (darker + 0.05);
};

const blend = (overlay: string, background: string): string => {
  const channels = overlay.match(/[\d.]+/g)?.map(Number);
  if (!channels || channels.length !== 4) throw new Error(`Expected RGBA, got ${overlay}`);
  const alpha = channels[3];
  const rgb = [0, 1, 2].map(index =>
    Math.round(channels[index] * alpha + Number.parseInt(background.slice(1 + index * 2, 3 + index * 2), 16) * (1 - alpha)));
  return `#${rgb.map(channel => channel.toString(16).padStart(2, "0")).join("")}`;
};

for (const palette of PALETTES) {
  for (const mode of ["light", "dark"]) {
    describe(`${palette} / ${mode} WCAG 2.2 contrast`, () => {
      const color = colorsFor(palette, mode);
      function check(ink: string, backgrounds: string[], minimum = 4.5) {
        for (const bg of backgrounds) {
          expect(contrast(color(ink), color(bg)), `${ink} on ${bg}`).toBeGreaterThanOrEqual(minimum);
        }
      }

      const surfaces = ["surface", "surface-subtle", "surface-raised", "canvas", "selected",
        "success-bg", "warning-bg", "error-bg", "info-bg"];
      it("checks normal and muted text, links and disabled controls", () => {
        for (const ink of ["text", "text-muted", "brand"]) check(ink, surfaces);
        check("disabled-text", ["disabled-surface", "surface", "canvas"]);
        check("on-brand", ["brand", "brand-hover", "score-fill", "success"]);
        check("brand-hover", ["surface"]);
        check("on-recording", ["recording"]);
        check(mode === "light" ? "surface" : "canvas", ["error"]);
      });
      it("checks focus and meaningful borders against adjacent colours", () => {
        check("border-control", [...surfaces, "disabled-surface"], 3);
        check("selected-border", surfaces, 3);
        check("focus", surfaces, 3);
        check("focus-on-brand", ["brand", "brand-hover", "error", "recording"], 3);
      });
      it("checks status text, status boundaries and CEFR badges", () => {
        for (const status of ["success", "warning", "error", "info"]) {
          const backgrounds = [status + "-bg", "surface", "surface-subtle", "canvas"];
          check(status, backgrounds);
          check(status + "-border", backgrounds, 3);
        }
        for (const level of ["a1", "a2", "b1", "b2", "c1", "c2"]) {
          check(`cefr-${level}-text`, [`cefr-${level}-bg`]);
        }
      });
      it("checks chart lines, axes, timer, progress tracks and recording meter", () => {
        for (const ink of ["chart-line", "chart-grid", "score-marker", "recording", "success"]) {
          check(ink, ["surface", "surface-subtle", "error-bg"], 3);
        }
        check("score-fill", ["surface", "score-track"], 3);
        check("success", ["score-track", "success-bg"], 3);
        check("on-brand", ["brand-hover"], 3);
      });
      it("checks the Home panel, readiness ring, actions and disabled draft", () => {
        check("practice-ink", ["practice-panel", "practice-inset"]);
        check("practice-action-ink", ["practice-action", "practice-action-hover"]);
        check("practice-action", ["practice-panel"], 3);
        check("practice-action-hover", ["practice-panel"], 3);
        check("practice-disabled", ["practice-panel"]);
        const panel = color("practice-panel");
        const disabledBorder = blend(color("practice-disabled-border"), panel);
        expect(contrast(disabledBorder, panel)).toBeGreaterThanOrEqual(3);
        const fill = blend(color("practice-tint"), panel);
        const border = blend(color("practice-border"), fill);
        expect(contrast(color("practice-ink"), fill)).toBeGreaterThanOrEqual(4.5);
        expect(contrast(border, fill)).toBeGreaterThanOrEqual(3);
        expect(contrast(border, panel)).toBeGreaterThanOrEqual(3);
      });
    });
  }
}
