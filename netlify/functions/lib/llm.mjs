// LLM client (Groq or Anthropic) with token + cost accounting.
//
// Provider is chosen by environment variables:
//   PMRA_PROVIDER = "groq" | "anthropic"   (optional; auto-detected from keys)
//   GROQ_API_KEY       -> Groq (OpenAI-compatible API), default model openai/gpt-oss-120b
//   ANTHROPIC_API_KEY  -> Anthropic Messages API, default model claude-sonnet-5-5
// Prices are USD per million tokens; override with PRICE_IN_PER_MTOK / PRICE_OUT_PER_MTOK.

const DEFAULTS = {
  groq: { model: "openai/gpt-oss-120b", priceIn: "0.33", priceOut: "0.71" },
  anthropic: { model: "claude-sonnet-5-5", priceIn: "3", priceOut: "15" },
};

const pickProvider = () => {
  const p = (process.env.PMRA_PROVIDER || "").toLowerCase();
  if (p === "groq" || p === "anthropic") return p;
  if (process.env.GROQ_API_KEY) return "groq";
  if (process.env.ANTHROPIC_API_KEY) return "anthropic";
  return "groq";
};

export const PROVIDER = pickProvider();
export const MODEL = process.env.PMRA_MODEL || DEFAULTS[PROVIDER].model;
const PRICE_IN = parseFloat(process.env.PRICE_IN_PER_MTOK || DEFAULTS[PROVIDER].priceIn);
const PRICE_OUT = parseFloat(process.env.PRICE_OUT_PER_MTOK || DEFAULTS[PROVIDER].priceOut);

export const hasKey = () =>
  Boolean(PROVIDER === "groq" ? process.env.GROQ_API_KEY : process.env.ANTHROPIC_API_KEY);
export const newUsage = () => ({ input_tokens: 0, output_tokens: 0, cost_usd: 0, calls: 0 });
export const addUsage = (a, b) => { for (const k in b) a[k] += b[k]; return a; };
export const estTokens = (s) => Math.max(1, Math.floor(s.length / 4));

const usageOf = (tin, tout) => ({
  input_tokens: tin, output_tokens: tout,
  cost_usd: (tin * PRICE_IN + tout * PRICE_OUT) / 1e6, calls: 1,
});

async function groqComplete(system, user, maxTokens) {
  const reasoning = /gpt-oss|qwen3|deepseek-r1/i.test(MODEL);
  const body = {
    model: MODEL,
    temperature: 0,
    messages: [{ role: "system", content: system }, { role: "user", content: user }],
    // Reasoning models spend part of the budget "thinking"; leave room for the answer.
    max_completion_tokens: reasoning ? maxTokens + 2048 : maxTokens,
  };
  if (/gpt-oss/i.test(MODEL)) body.reasoning_effort = process.env.GROQ_REASONING_EFFORT || "low";

  const r = await fetch("https://api.groq.com/openai/v1/chat/completions", {
    method: "POST",
    headers: { Authorization: `Bearer ${process.env.GROQ_API_KEY}`, "content-type": "application/json" },
    body: JSON.stringify(body),
  });
  if (r.status === 429) throw new Error("Groq rate limit reached. Please try again in a minute.");
  if (!r.ok) throw new Error(`Groq API ${r.status}: ${(await r.text()).slice(0, 300)}`);
  const d = await r.json();
  const text = (d.choices?.[0]?.message?.content || "").trim();
  if (!text) throw new Error("Groq returned an empty answer.");
  const u = d.usage || {};
  return { text, usage: usageOf(u.prompt_tokens || 0, u.completion_tokens || 0) };
}

async function anthropicComplete(system, user, maxTokens) {
  const r = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "x-api-key": process.env.ANTHROPIC_API_KEY, "anthropic-version": "2023-06-01",
      "content-type": "application/json" },
    body: JSON.stringify({ model: MODEL, max_tokens: maxTokens, temperature: 0, system,
      messages: [{ role: "user", content: user }] }),
  });
  if (!r.ok) throw new Error(`Anthropic API ${r.status}: ${(await r.text()).slice(0, 300)}`);
  const d = await r.json();
  const text = d.content.filter((b) => b.type === "text").map((b) => b.text).join("");
  return { text, usage: usageOf(d.usage.input_tokens, d.usage.output_tokens) };
}

export async function complete(system, user, maxTokens = 600) {
  return PROVIDER === "groq"
    ? groqComplete(system, user, maxTokens)
    : anthropicComplete(system, user, maxTokens);
}

export const parseJSON = (t) => {
  const s = t.trim().replace(/^```(?:json)?/m, "").replace(/```$/m, "").trim();
  try { return JSON.parse(s); } catch { /* fall through */ }
  const m = s.match(/\{[\s\S]*\}/); // models sometimes add a sentence around the JSON
  if (m) return JSON.parse(m[0]);
  throw new Error("Model did not return valid JSON");
};
