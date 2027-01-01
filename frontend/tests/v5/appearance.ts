import { expect, type Page } from "../fixtures";
import en from "../../../locales/en.json" with { type: "json" };

export async function checkAppearance(page: Page) {
  const title = page.getByTestId("task.prompt");
  await expect(title).toHaveCSS("font-family", /Georgia/);
  await page.addStyleTag({ content: "* { transition: none !important }" });
  const failures = await page.evaluate(palettes => {
    const root = document.documentElement;
    const problems: string[] = [];
    const luminance = (rgb: string) => {
      const [r, g, b] = rgb.match(/[\d.]+/g)!.map(Number).map(n => n / 255)
        .map(c => c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
      return 0.2126 * r + 0.7152 * g + 0.0722 * b;
    };
    root.style.fontSize = "200%";
    const { theme, palette } = root.dataset;
    for (const palette of palettes) {
      root.dataset.palette = palette;
      for (const theme of ["light", "dark"]) {
        root.dataset.theme = theme;
        const id = palette + "/" + theme;
        const expected = theme === "light" ? "#fbfaf7" : "#161922";
        const canvas = () => getComputedStyle(root).getPropertyValue("--color-canvas").trim();
        if (palette === "indigo") {
          if (canvas() !== expected) problems.push(id + " paper");
        } else {
          const color = canvas();
          root.removeAttribute("data-v5");
          if (color !== canvas()) problems.push(id + " palette");
          root.dataset.v5 = "";
        }
        if (root.scrollWidth > root.clientWidth) problems.push(id + " page overflow");
        for (const node of document.querySelectorAll<HTMLElement>("header a,header h1,main :is(h2,p,strong,a,button,label,input,select,summary)")) {
          if (!node.offsetWidth) continue;
          let surface = node;
          while (surface.parentElement && getComputedStyle(surface).backgroundColor === "rgba(0, 0, 0, 0)") surface = surface.parentElement;
          const bg = luminance(getComputedStyle(surface).backgroundColor);
          const fg = luminance(getComputedStyle(node).color);
          const ratio = (Math.max(bg, fg) + .05) / (Math.min(bg, fg) + .05);
          if (ratio < 4.5) problems.push(id + " " + node.tagName + " contrast " + ratio);
          if (node.scrollWidth > node.clientWidth + 1) problems.push(id + " " + node.tagName + " overflow");
        }
      }
    }
    root.style.removeProperty("font-size");
    root.dataset.theme = theme;
    root.dataset.palette = palette;
    return problems;
  }, Object.keys(en.settings.palette_names));
  expect(failures).toEqual([]);
}
