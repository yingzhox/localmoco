import assert from "node:assert/strict";
import { createHash } from "node:crypto";

const priorities = {
  P0: ["🔴", "Critical", "Drop everything; release-blocking or incident risk."],
  P1: ["🟠", "High", "Should block merge until fixed."],
  P2: ["🟡", "Medium", "Real issue; fix soon or before follow-up release."],
  P3: ["🔵", "Low", "Non-blocking improvement or risk to track."],
};
const decisions = { APPROVE: "✅", REQUEST_CHANGES: "🛑", NEEDS_DISCUSSION: "💬" };
const safety = { SAFE: "🟢", CAUTION: "🟡", UNSAFE: "🔴" };
const categories = [
  "correctness",
  "security",
  "data-integrity",
  "performance",
  "reliability",
  "maintainability",
  "testing",
  "developer-experience",
];

function meter(score) {
  assert(Number.isInteger(score) && score >= 1 && score <= 5, "Expected score 1–5");
  const mood = ["🫠", "😬", "🙂", "😎", "🤩"][score - 1];
  return `${"★".repeat(score)}${"☆".repeat(5 - score)} ${mood} ${score}/5`;
}

function row(scope, { decision, quality, safety: risk }, issues, counted) {
  assert(Object.hasOwn(decisions, decision) && Object.hasOwn(safety, risk), "Invalid recommendation");
  const verdict = issues.some((f) => ["P0", "P1"].includes(f.severity))
    ? "❌ patch is incorrect"
    : "✅ patch is correct";
  const counts = Object.entries(priorities)
    .map(([key, [icon]]) => `${icon} ${counted.filter((f) => f.severity === key).length}`)
    .join(" · ");
  return `| **${scope}** | ${verdict} | ${counts} | ${meter(quality)} | ${safety[risk]} ${risk} | ${decisions[decision]} ${decision} |`;
}

function fingerprint({ path, category, title }) {
  const normalized = title
    .toLowerCase()
    .replace(/<!--[\s\S]*?-->/g, " ")
    .replace(/[^a-z0-9]+/g, " ")
    .trim();
  return createHash("sha256").update(`${path}:${category}:${normalized}`).digest("hex").slice(0, 16);
}

// GitHub's patch numbers advance only for added and context lines.
function newLines(patch) {
  const lines = new Map();
  let number;
  for (const line of (patch ?? "").split("\n")) {
    const hunk = /^@@ -\d+(?:,\d+)? \+(\d+)/.exec(line);
    if (hunk) number = Number(hunk[1]);
    else if (number && /^[+ ]/.test(line)) lines.set(number++, line.slice(1));
  }
  return lines;
}

function fence(text, language) {
  const ticks = "`".repeat(Math.max(3, ...Array.from(text.matchAll(/`+/g), (m) => m[0].length + 1)));
  return `${ticks}${language}\n${text}\n${ticks}`;
}

function inline(f, key, line, review, suggest, moved) {
  const [icon, tone, impact] = priorities[f.severity];
  const placement = moved ? `, reanchored from ${f.line}-${f.line}` : "";
  const fix = f.replacement?.replace(/\r\n/g, "\n").trimEnd();
  const end = line + f.snippet.split("\n").length - 1;
  const number = review.url.split("/").at(-1);
  const prompt = [
    `In ${f.path} around line ${line} (pull request #${number}, reviewed at ${review.head.slice(0, 7)}):`,
    f.title,
    f.body.trim(),
    ...(!suggest && fix ? ["Replacement the reviewer proposed for the quoted lines:", fix] : []),
    "Check this against the current code first. If it no longer applies, say so and change nothing.",
  ].join("\n\n");
  const body = [
    `<!-- codex-agentic-review:${key} -->\n<!-- codex-agentic-review-placement: snippet${placement} -->\n### ${icon} ${f.severity} ${tone}: ${f.title}`,
    `| Signal | Value |
| --- | --- |
| Priority | ${icon} **${f.severity} ${tone}** |
| Category | \`${f.category}\` |
| Confidence | **${f.confidence.toFixed(2)}** |`,
    f.body,
    ...(suggest ? [fence(fix, "suggestion")] : []),
    `_Impact: ${impact}_`,
    `<details>\n<summary>🤖 Prompt for your agent</summary>\n\n${fence(prompt, "text")}\n</details>`,
  ].join("\n\n");
  return {
    path: f.path,
    side: "RIGHT",
    line: suggest ? end : line,
    body,
    ...(suggest && end > line ? { start_line: line, start_side: "RIGHT" } : {}),
  };
}

export function render(review, files, previous, withSuggestions = true) {
  const { findings, carried_forward: carried, scores, concerns, inspected } = review;
  const issues = [...findings, ...carried];
  assert(review.explanation.trim() && review.confidence >= 0 && review.confidence <= 1);
  assert(Array.isArray(concerns) && Array.isArray(inspected) && inspected.length);
  const roots = new Map();
  const seen = new Set();
  for (const comment of previous) {
    const key = /^<!-- codex-agentic-review:([a-f0-9]{16}) -->/.exec(comment.body)?.[1];
    if (!key || comment.in_reply_to_id) continue;
    roots.set(String(comment.id), comment);
    seen.add(key);
  }
  const live = carried.map((f) => {
    const prior = roots.get(String(f.id));
    assert(prior && f.evidence.trim(), `Missing prior finding or evidence for ${f.id}`);
    const label = prior.path + (prior.line ? `:${prior.line}` : "");
    return `- [${label}](${review.url}#discussion_r${prior.id}) — ${f.evidence.replace(/\s+/g, " ")}`;
  });
  const accepted = issues.filter((f) => f.accepted !== undefined);
  for (const f of issues) {
    assert(Object.hasOwn(priorities, f.severity), "Invalid severity");
    assert(f.accepted === undefined || f.accepted.trim(), "Acceptance needs evidence");
  }
  const comments = [],
    counted = [],
    unplaced = [];
  const byCategory = new Map();
  let skipped = 0,
    reanchored = 0,
    rescued = 0,
    suggested = 0;
  for (const f of findings) {
    assert(f.title.trim() && f.body.trim() && categories.includes(f.category));
    assert(f.confidence >= (["P0", "P1"].includes(f.severity) ? 0.75 : 0.6) && f.confidence <= 1);
    assert(Number.isInteger(f.line) && f.line > 0 && f.snippet.trim());
    const quote = f.snippet.split("\n");
    assert(quote.length <= 5 && !/`{3,}suggestion/.test(f.body));
    const lines = newLines(files.find((file) => file.filename === f.path)?.patch);
    const matches = [...lines.keys()].filter((n) => quote.every((s, i) => lines.get(n + i) === s));
    const line = matches.includes(f.line) ? f.line : matches.length === 1 ? matches[0] : null;
    if (!line) {
      const label = `${f.path}:${f.line}`;
      const escape = (s) => s.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
      unplaced.push(
        `<details>\n<summary>${priorities[f.severity][0]} ${f.severity} · <code>${escape(label)}</code> · ${escape(f.title)}</summary>\n\n${f.body}\n\n</details>`,
      );
      continue;
    }
    const moved = lines.has(f.line) && Math.abs(line - f.line) > 2;
    if (!lines.has(f.line)) rescued++;
    if (moved) reanchored++;
    counted.push(f);
    byCategory.set(f.category, (byCategory.get(f.category) ?? 0) + 1);
    const key = fingerprint(f);
    if (seen.has(key)) {
      skipped++;
      continue;
    }
    seen.add(key);
    const suggest = withSuggestions && Boolean(f.replacement?.trim());
    if (suggest) suggested++;
    comments.push(inline(f, key, line, review, suggest, moved));
  }

  const placed = [...counted, ...carried];
  const open = (f) => !f.accepted;
  const stats = [
    `${counted.length} counted`,
    `${comments.length} inline`,
    `${skipped} duplicate skipped`,
    `${unplaced.length} invalid-location skipped`,
    `${reanchored} re-anchored`,
  ];
  if (suggested) stats.push(`${suggested} with a suggestion`);
  if (rescued) stats.push(`${rescued} rescued by snippet`);
  if (live.length) stats.push(`${live.length} carried forward`);
  if (accepted.length) stats.push(`${accepted.length} accepted`);
  const counts = [...byCategory]
    .sort(([a, x], [b, y]) => y - x || a.localeCompare(b))
    .map(([name, n]) => `\`${name}\` ${n}`);
  const details = [
    `**Go/no-go confidence** ${meter(review.go_no_go)}`,
    counts.length && `**Categories** ${counts.join(" · ")}`,
    `**Publishing** ${stats.join(" · ")}`,
    `**Inspected areas**\n${inspected.map((area) => "- " + area).join("\n")}`,
    live.length && `**Still live from earlier rounds**\n${live.join("\n")}`,
  ]
    .filter(Boolean)
    .join("\n\n");
  const body = [
    "<!-- codex-agentic-review-summary -->\n<!-- codex-agentic-review-complete -->\n## 🧭 Codex agentic review",
    `> ${review.explanation.replace(/\s*\n\s*/g, " ").trim()}`,
    [
      "| Scope | Verdict | Findings | Quality | Merge safety | Recommendation |",
      "| --- | --- | --- | --- | --- | --- |",
      row("All known issues", scores, issues, placed),
      row(
        "Excluding accepted",
        accepted.length ? review.excluding_accepted : scores,
        issues.filter(open),
        placed.filter(open),
      ),
    ].join("\n"),
    `**Confidence** ${review.confidence.toFixed(2)} · **Inline** 💬 ${comments.length}${unplaced.length ? ` · **Not placed** ${unplaced.length}` : ""} — _advisory; this review never blocks merge._`,
    accepted.length
      ? [
          `**Excluded as accepted** — the second row sets ${accepted.length === 1 ? "this aside; it is" : "these aside; they are"} still real.`,
          ...accepted.map((f) => `- ${f.title ?? `prior finding ${f.id}`} — ${f.accepted}`),
        ].join("\n")
      : "_Nothing has been marked accepted, so both rows describe the same set of issues._",
    concerns.length && `**Key concerns**\n${concerns.map((c, i) => `${i + 1}. ${c}`).join("\n")}`,
    unplaced.length &&
      `**Not placed inline** (${unplaced.length}) — The review could not tie these to a line of the diff, so they have no thread to reply on.\n\n${unplaced.join("\n\n")}`,
    `<details>\n<summary>Go/no-go, categories, inspected areas &amp; publishing stats</summary>\n\n${details}\n\n</details>`,
    "_Codex · read-only agentic review · advisory, never fails CI._",
  ]
    .filter(Boolean)
    .join("\n\n");
  assert(body.length <= 65536 && comments.every((c) => c.body.length <= 65536), "Shorten review for GitHub");
  return { commit_id: review.head, event: "COMMENT", body, comments };
}
