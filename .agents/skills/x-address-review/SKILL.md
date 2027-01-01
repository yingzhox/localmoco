---
name: x-address-review
description: "Inspect PR review comments, failing CI checks, or local /code-review findings; triage reasonable fixes vs. deferred items; implement fixes with tests; re-verify; push to the PR branch; and reply to/resolve each individual PR review comment."
---

Systematically resolves code review comments (from GitHub PR reviews, automated reviewers like CodeRabbit/Cubic, failing CI jobs, or a local `/code-review` run).

## Procedure

### 1. Collect all review findings and CI failures
- **If given a GitHub PR URL (or active PR tab):**
  1. Always inspect the **most recent review(s)** (sorted by timestamp / latest commit SHA) and **every currently unresolved inline comment thread** on the PR — never rely on older cached summaries or skip newer review rounds.
  2. Try `gh pr view <num> --json title,state,headRefName,reviews,comments,statusCheckRollup` and `gh api repos/<owner>/<repo>/pulls/<num>/comments --paginate` (plus `gh run view <id> --log-failed` for any failing check).
  3. If `gh` fails (e.g., local TLS or auth error), delegate a read-only inspection of the PR page (scrolling all the way to the newest review at the bottom of the timeline) and any failing GitHub Actions job logs to the `browser` subagent to extract every unresolved inline comment, the latest review summary, and exact CI error messages with file/line numbers.
  4. **Verify the local branch matches the PR's head branch** (`git branch --show-current`) before editing; check out the PR's head branch if different.
- **If addressing a local `/code-review` report:**
  Collect every item from both the `## Standards` and `## Spec` sections.

### 2. Triage reasonable fixes vs. deferred items
Separate findings into two explicit buckets before editing:
- **Address now:**
  - All failing CI checks (`rustfmt`, `clippy -D warnings`, `cargo test`, `cargo-deny`, `swift build`).
  - Correctness, concurrency, memory/lifecycle, privacy, security, and UI layout/sizing bugs.
  - High-signal Standards / Fowler smell cleanups that simplify the diff without scope creep.
- **Defer (state clearly why):**
  - Unimplemented features explicitly scoped to a later milestone or intentional placeholder shims tracked with a `TODO`.
  - Purely subjective style preferences that contradict repo rules (`AGENTS.md`).

### 3. Implement fixes and regression tests
- Apply minimal, targeted fixes for every item in the "Address now" bucket.
- Add or update unit tests whenever fixing a behavioral, parsing, or state-transition bug so the issue cannot regress.

### 4. Re-verify all checks
Run the full verification suite for the touched areas:
- Rust changes:
  ```bash
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  cargo deny check # when cargo-deny is installed locally
  ```
- macOS Swift changes:
  ```bash
  swift build --package-path apps/macos
  swift build -c release --package-path apps/macos
  # Also run `swift test --package-path apps/macos` when Swift test targets exist.
  ```

### 5. Commit and push (when on a PR branch)
- Confirm `git branch --show-current` matches the PR's head branch and inspect `git diff --cached --name-only` so unrelated pre-staged files are not accidentally included.
- Stage only the fix files, commit with explicit pathspecs (`git commit -m "fix(<scope>): <concise summary>" -- <files>`), and run `git push` so CI re-runs automatically.

### 6. Reply to and resolve individual PR comment threads
When addressing a GitHub PR, update **each individual inline review thread** after pushing so reviewers know the exact disposition of every comment:
- **Fixed / handled comments:**
  - Reply inline to that specific comment thread referencing the fix commit SHA and a 1-sentence summary (e.g., `"Fixed in <sha>: verified original PID and focused AXUIElement before inserting."`).
  - Resolve the conversation thread once replied.
- **Deferred / rejected comments:**
  - Reply inline to that specific comment thread with a clear, concise rationale (e.g., `"Deferred to M3: ..."` or `"Won't fix: ..."`).
  - Leave the thread **unresolved** for human reviewers to confirm (or resolve only if the user explicitly asked to resolve deferred/advisory threads).
- **How to post replies and resolve threads:**
  1. Prefer `gh`:
     - Reply inline: `gh api -X POST repos/<owner>/<repo>/pulls/<num>/comments/<comment_id>/replies -f body="..."`
     - Resolve thread: `gh api graphql -f query='mutation($id:ID!){resolveReviewThread(input:{threadId:$id}){thread{isResolved}}}' -f id="<thread_node_id>"`
  2. If `gh` fails (e.g., local TLS or auth error), delegate replying to each individual inline comment thread and clicking **Resolve conversation** on fixed threads to the `browser` subagent on the PR page. Never merge the PR.

### 7. Report summary to the user
Report a concise itemized summary of:
1. Every review/CI issue fixed (with clickable file links) and which inline threads were replied to and resolved.
2. Any findings intentionally deferred or rejected (with rationale and inline reply confirmation).
3. Verification results and the pushed commit SHA (if pushed).
