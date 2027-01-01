import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync, realpathSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { render } from "./render.mjs";

function github(endpoint, payload) {
  const args = ["api", endpoint, "--hostname", "github.com"];
  if (payload) args.push("--method", "POST", "--input", "-");
  else if (endpoint.endsWith("/files") || endpoint.endsWith("/comments")) args.push("--paginate", "--slurp");
  const output = execFileSync("gh", args, {
    input: JSON.stringify(payload),
    encoding: "utf8",
    maxBuffer: 64 * 1024 * 1024,
  });
  return JSON.parse(output);
}

export function reviewPR(review, post, request = github) {
  const number = /^https:\/\/github\.com\/[^/]+\/[^/]+\/pull\/([1-9]\d*)$/.exec(review.url)?.[1];
  assert(number, "Use the canonical GitHub pull request URL");
  const pr = `repos/{owner}/{repo}/pulls/${number}`;
  const files = request(`${pr}/files`).flat();
  const comments = request(`${pr}/comments`).flat();

  function submit(suggestions) {
    const payload = render(review, files, comments, suggestions);
    const current = request(pr);
    assert.equal(current.html_url, review.url, "PR does not belong to this repository");
    assert.equal(current.state, "open", "PR is closed");
    assert.equal(current.base.sha, review.base, "PR base changed, review again");
    assert.equal(current.head.sha, review.head, "PR head changed, review again");
    if (!post) return payload;
    try {
      return request(`${pr}/reviews`, payload).html_url;
    } catch (error) {
      // A definite rejection can be retried once without multi-line suggestions.
      const rejected =
        error instanceof Error && "stderr" in error && /\(HTTP 422\)/.test(String(error.stderr));
      if (!suggestions || !rejected || !payload.comments.some((c) => c.body.includes("```suggestion\n"))) {
        throw error;
      }
      return submit(false);
    }
  }
  return submit(true);
}

if (process.argv[1] && realpathSync(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , file, mode] = process.argv;
  assert(
    file && process.argv.length <= 4 && (!mode || mode === "--post"),
    "Usage: node review.mjs FILE [--post]",
  );
  const result = reviewPR(JSON.parse(readFileSync(file, "utf8")), mode === "--post");
  console.log(mode ? result : JSON.stringify(result, null, 2));
}
