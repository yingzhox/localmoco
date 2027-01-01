import assert from "node:assert/strict";
import { test } from "node:test";
import { reviewPR } from "./review.mjs";

const scores = { decision: "APPROVE", safety: "SAFE", quality: 5 };
const review = {
  url: "https://github.com/owner/localmoco/pull/7",
  base: "a".repeat(40),
  head: "b".repeat(40),
  explanation: "Reviewed cancellation.",
  confidence: 0.9,
  go_no_go: 4,
  scores,
  concerns: [],
  inspected: ["session.rs"],
  findings: [],
  carried_forward: [],
};
const finding = {
  title: "Check session",
  body: "Late callback can inject text.",
  path: "session.rs",
  line: 10,
  snippet: "    inject();\n    finish();",
  replacement: "    finish_if_active();",
  confidence: 0.95,
  severity: "P1",
  category: "correctness",
};
const blocking = {
  ...review,
  findings: [finding],
  scores: { decision: "REQUEST_CHANGES", safety: "UNSAFE", quality: 2 },
};
const patch =
  "@@ -1 +1 @@\n-old\n+new\n@@ -9,2 +9,3 @@\n fn callback() {\n-    send();\n+    inject();\n+    finish();";

/** @param {{state?: object, prior?: object[], failure?: number}} [options] */
function github({ state = {}, prior = [], failure = 0 } = {}) {
  const writes = [];
  function request(endpoint, payload) {
    const pr = "repos/{owner}/{repo}/pulls/7";
    if (endpoint === pr)
      return {
        state: "open",
        html_url: review.url,
        head: { sha: review.head },
        base: { sha: review.base },
        ...state,
      };
    if (endpoint === pr + "/files") return [[], [{ filename: finding.path, patch }]];
    if (endpoint === pr + "/comments") return [[], prior];
    assert.equal(endpoint, pr + "/reviews");
    writes.push(payload);
    if (failure && writes.length === 1)
      throw Object.assign(new Error("failed"), { stderr: `gh: failed (HTTP ${failure})` });
    return { html_url: review.url + "#pullrequestreview-1" };
  }
  return { request, writes };
}

test("preview is read-only and a clean PR still gets one advisory review", () => {
  const { request, writes } = github();
  const preview = reviewPR(review, false, request);
  assert.equal(writes.length, 0);
  assert.equal(reviewPR(review, true, request), review.url + "#pullrequestreview-1");
  assert.deepEqual(writes, [preview]);
  assert.equal(preview.commit_id, review.head);
  assert.equal(preview.event, "COMMENT");
  assert.deepEqual(preview.comments, []);
  assert.match(preview.body, /<!-- codex-agentic-review-complete -->/);
});

test("a blocker remains advisory and the suggestion spans only the exact quote", () => {
  const { request, writes } = github();
  reviewPR(blocking, true, request);
  const [payload] = writes;
  assert.equal(payload.event, "COMMENT");
  const [comment] = payload.comments;
  assert.equal(comment.start_line, 10);
  assert.equal(comment.line, 11);
  assert.equal(comment.side, "RIGHT");
  assert.ok(comment.body.includes("```suggestion\n" + finding.replacement));
  assert.match(comment.body, /Prompt for your agent/);
  const lost = reviewPR({ ...blocking, findings: [{ ...finding, snippet: "    send();" }] }, false, request);
  assert.equal(lost.comments.length, 0);
  assert.ok(lost.body.includes(finding.body));
  assert.match(lost.body, /patch is incorrect/);
});

test("a prior thread is not reposted and accepted blockers affect only the all-issues verdict", () => {
  const [comment] = reviewPR(blocking, false, github().request).comments;
  const { request } = github({ prior: [{ ...comment, id: 42 }] });
  assert.equal(reviewPR(blocking, false, request).comments.length, 0);
  const payload = reviewPR(
    {
      ...blocking,
      findings: [],
      excluding_accepted: scores,
      carried_forward: [
        { id: 42, evidence: "Still present", severity: "P1", accepted: "Deferred by owner in thread" },
      ],
    },
    false,
    request,
  );
  assert.match(payload.body, /All known issues.*patch is incorrect.*🟠 1/);
  assert.match(payload.body, /Excluding accepted.*patch is correct.*🟠 0/);
  assert.match(payload.body, /#discussion_r42\) — Still present/);
});

test("reject a different PR, closed PR or moving base or head before writing", () => {
  for (const state of [
    { html_url: "elsewhere" },
    { state: "closed" },
    { base: { sha: "new" } },
    { head: { sha: "new" } },
  ]) {
    const { request, writes } = github({ state });
    assert.throws(() => reviewPR(blocking, true, request), /PR/);
    assert.equal(writes.length, 0);
  }
});

test("retry only a rejected suggestion, preserving the proposed fix as text", () => {
  const { request, writes } = github({ failure: 422 });
  reviewPR(blocking, true, request);
  assert.equal(writes.length, 2);
  const [plain] = writes[1].comments;
  assert.equal(plain.line, 10);
  assert.ok(!plain.body.includes("```suggestion"));
  assert.ok(plain.body.includes(finding.replacement));
  for (const { failure, input } of [
    { failure: 502, input: blocking },
    { failure: 422, input: review },
  ]) {
    const mock = github({ failure });
    assert.throws(() => reviewPR(input, true, mock.request), /failed/);
    assert.equal(mock.writes.length, 1);
  }
});
