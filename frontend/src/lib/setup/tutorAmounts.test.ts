import { expect, it } from "vitest";
import { maximumAmounts } from "./tutorAmounts";

it("preserves every approved decimal place in dollars and cents", () => {
  expect(maximumAmounts("0.014", "en")).toEqual({ amount: "$0.014", cents: "1.4" });
  expect(maximumAmounts("0.0140", "it")).toEqual({ amount: "0,0140 $", cents: "1,40" });
  expect(maximumAmounts("0.0000009", "en")).toEqual({ amount: "$0.0000009", cents: "0.00009" });
});
