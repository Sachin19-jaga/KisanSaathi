// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App.jsx";

const ASK = {
  answer: "PM-KISAN gives Rs 6,000 per year [1].\nPaid in three instalments.",
  language: "en", found: true, mode: "hybrid_graph",
  citations: [{ n: 1, doc_id: "pmk", page: 2 }],
  sources: [
    { n: 1, doc_id: "pmk", title: "PM-KISAN Guidelines", page: 2, extraction: "text", snippet: "income support of Rs 6,000 per year" },
    { n: 2, doc_id: "go", title: "TN Government Order", page: 96, extraction: "ocr", snippet: "well subsidy Rs 1.20 lakh", needs_review: true },
  ],
  notes: ["Please verify the details on the official portal."],
  attribution: [{ sentence: "Paid in three instalments.", weak: true, final: [], model: [], support: 0.05, changed: false }],
  timing: { retrieval_s: 1.2, generation_s: 8.4 },
};
const LINK = { backend: "json", schemes: ["pm_kisan"], relations_asked: ["OFFERS"],
  facts: [{ scheme: "pm_kisan", rel: "OFFERS", object: "income support of Rs 6,000 per year", evidence: "an income support of Rs 6,000", doc_id: "pmk", page: 2 }] };

let calls;
function mockFetch(askResponse = () => ({ status: 200, body: ASK })) {
  calls = [];
  globalThis.fetch = vi.fn(async (url, opts = {}) => {
    calls.push({ url: String(url), opts });
    const u = String(url);
    let r = { status: 200, body: {} };
    if (u.startsWith("/health")) r = { status: 200, body: { status: "ok" } };
    else if (u.startsWith("/graph/link")) r = { status: 200, body: LINK };
    else if (u.startsWith("/ask")) r = askResponse();
    else if (u.startsWith("/feedback")) r = { status: 200, body: { ok: true } };
    return { ok: r.status < 400, status: r.status, statusText: "x", json: async () => r.body };
  });
}

beforeEach(() => { localStorage.clear(); mockFetch(); });
afterEach(cleanup);

const ask = async (text) => {
  fireEvent.change(screen.getByRole("textbox"), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: "Send" }));
};

describe("KisanSaathi UI", () => {
  it("shows examples and sends one as a question", async () => {
    render(<App />);
    fireEvent.click(await screen.findByText("What documents are required for PM-KISAN?"));
    await screen.findByText(/PM-KISAN gives Rs 6,000/);
    const body = JSON.parse(calls.find((c) => c.url === "/ask").opts.body);
    expect(body).toEqual({ question: "What documents are required for PM-KISAN?", mode: "hybrid_graph", k: 5 });
  });

  it("renders citations, cited sources, notes, unsupported sentences and the why panel", async () => {
    render(<App />);
    await ask("How much does PM-KISAN pay?");
    const cite = await screen.findByRole("button", { name: /source 1/ });
    expect(screen.getByText("PM-KISAN Guidelines")).toBeTruthy();
    expect(screen.getByText(/Please verify the details/)).toBeTruthy();
    expect(screen.getAllByText(/Paid in three instalments\./).length).toBeGreaterThan(0); // answer text + unsupported banner
    expect(screen.getByText(/These sentences were not found/)).toBeTruthy();
    expect(screen.getByText("How this answer was found")).toBeTruthy();
    expect(screen.getAllByText("PM-KISAN").length).toBeGreaterThan(0); // recognised scheme chip
    expect(screen.getByText("Also considered (1)")).toBeTruthy();
    fireEvent.click(cite);
    await waitFor(() => expect(document.querySelector(".source.flash")).toBeTruthy());
  });

  it("shows a friendly message when the language model is down", async () => {
    mockFetch(() => ({ status: 503, body: { detail: "Ollama call failed" } }));
    render(<App />);
    await ask("How much does PM-KISAN pay?");
    await screen.findByText(/answer model is not reachable/);
  });

  it("switches the interface to Tamil", async () => {
    render(<App />);
    fireEvent.click(await screen.findByText("தமிழ்"));
    expect(screen.getByPlaceholderText("உங்கள் கேள்வியை இங்கே தட்டச்சு செய்யவும்…")).toBeTruthy();
    expect(document.documentElement.lang).toBe("ta");
  });

  it("sends feedback once", async () => {
    render(<App />);
    await ask("How much does PM-KISAN pay?");
    fireEvent.click(await screen.findByRole("button", { name: "Helpful" }));
    await waitFor(() => expect(calls.some((c) => c.url === "/feedback")).toBe(true));
    const fb = JSON.parse(calls.find((c) => c.url === "/feedback").opts.body);
    expect(fb.rating).toBe(1);
    expect(fb.question).toBe("How much does PM-KISAN pay?");
    expect(screen.getByRole("button", { name: "Helpful" }).disabled).toBe(true);
  });

  it("restores the conversation after a reload", async () => {
    const { unmount } = render(<App />);
    await ask("How much does PM-KISAN pay?");
    await screen.findByText(/PM-KISAN gives Rs 6,000/);
    unmount();
    render(<App />);
    expect(await screen.findByText(/PM-KISAN gives Rs 6,000/)).toBeTruthy();
  });
});
