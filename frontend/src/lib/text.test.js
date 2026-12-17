import { describe, expect, it } from "vitest";
import { detectLang, formatSeconds, friendlyError, groupSources, splitCitations, stripCitations, weakSentences } from "./text.js";
import { STRINGS } from "../i18n.js";

describe("citations", () => {
  it("splits text and markers, including grouped markers", () => {
    expect(splitCitations("Pays Rs 6,000 [1][2]. See [3, 4]")).toEqual([
      { type: "text", value: "Pays Rs 6,000 " },
      { type: "cite", nums: [1] },
      { type: "cite", nums: [2] },
      { type: "text", value: ". See " },
      { type: "cite", nums: [3, 4] },
    ]);
    expect(splitCitations("no markers")).toEqual([{ type: "text", value: "no markers" }]);
  });
  it("strips markers for speech", () => {
    expect(stripCitations("Rs 6,000 per year [1][2].")).toBe("Rs 6,000 per year.");
  });
});

describe("language", () => {
  it("detects Tamil vs English", () => {
    expect(detectLang("பிஎம் கிசான் தொகை எவ்வளவு?")).toBe("ta");
    expect(detectLang("How much does PM-KISAN pay?")).toBe("en");
    expect(detectLang("123 ???")).toBe("en");
  });
});

describe("response helpers", () => {
  const res = {
    sources: [{ n: 1 }, { n: 2 }, { n: 3 }],
    citations: [{ n: 2 }],
    attribution: [{ sentence: "a", weak: false }, { sentence: "b", weak: true }],
  };
  it("groups cited and other sources", () => {
    const g = groupSources(res);
    expect(g.cited.map((s) => s.n)).toEqual([2]);
    expect(g.others.map((s) => s.n)).toEqual([1, 3]);
    expect(groupSources({})).toEqual({ cited: [], others: [] });
  });
  it("lists unsupported sentences", () => {
    expect(weakSentences(res)).toEqual(["b"]);
    expect(weakSentences({})).toEqual([]);
  });
  it("maps errors to friendly messages in both languages", () => {
    for (const lang of ["en", "ta"]) {
      const t = STRINGS[lang];
      expect(friendlyError({ status: 503 }, t)).toBe(t.errLlm);
      expect(friendlyError({ status: 409 }, t)).toBe(t.errNoDocs);
      expect(friendlyError({ name: "AbortError" }, t)).toBe(t.cancelled);
      expect(friendlyError(new TypeError("fetch failed"), t)).toBe(t.errNetwork);
    }
  });
  it("formats elapsed time", () => {
    expect(formatSeconds(7.2)).toBe("7s");
    expect(formatSeconds(125)).toBe("2m 5s");
  });
  it("has the same keys in English and Tamil", () => {
    expect(Object.keys(STRINGS.ta).sort()).toEqual(Object.keys(STRINGS.en).sort());
  });
});
