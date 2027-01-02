import { createTranslator } from "@/lib/i18n";

// Approval uses the exact decimal string. Preserve its digits in both units.
export function maximumAmounts(usd: string, locale: string) {
  const places = Math.max(3, usd.split(".")[1]?.length ?? 0);
  const fixed = (value: number, digits: number) => new Intl.NumberFormat(locale, {
    minimumFractionDigits: digits, maximumFractionDigits: digits,
  }).format(value);
  const amount = fixed(Number(usd), places);
  return { amount: locale === "en" ? "$" + amount : amount + " $", cents: fixed(Number(usd) * 100, places - 2) };
}

export function reportedCost(usd: number | null | undefined, locale: Parameters<typeof createTranslator>[0]) {
  if (usd == null || usd <= 0) return null;
  const t = createTranslator(locale);
  const cents = new Intl.NumberFormat(locale, { maximumFractionDigits: 2 }).format(usd * 100);
  return usd < 0.0001 ? t("take.tiny_cost") : t("take.reported_cost", { cents });
}
