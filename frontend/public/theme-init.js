(function () {
  var appearance = "system";
  var root = document.documentElement;
  try {
    root.dataset.palette = window.localStorage.getItem("vostavo.palette.v1") || "indigo";
    var stored = window.localStorage.getItem("vostavo.appearance.v1");
    if (stored === "light" || stored === "dark" || stored === "system") appearance = stored;
  } catch (_) {
    // First paint follows the operating system when storage is blocked.
  }
  var dark = appearance === "dark" || appearance === "system" &&
    typeof window.matchMedia === "function" && window.matchMedia("(prefers-color-scheme: dark)").matches;
  var theme = dark ? "dark" : "light";
  // The stylesheet is render-blocking. Unknown IDs inherit Indigo from :root.
  root.dataset.palette = getComputedStyle(root).getPropertyValue("--palette-id").trim() || "indigo";
  root.dataset.theme = theme;
  root.style.colorScheme = theme;
})();
