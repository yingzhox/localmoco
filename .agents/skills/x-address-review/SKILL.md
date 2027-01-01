---
name: x-address-review
description: "Inspect PR review comments, failing CI checks, or local /code-review findings; triage reasonable fixes vs. deferred items; implement fixes with tests; re-verify; and push to the PR branch."
---

Systematically resolves code review comments (from GitHub PR reviews, automated reviewers like CodeRabbit/Cubic, failing CI jobs, or a local `/code-review` run).

## Procedure

### 1. Collect all review findings and CI failures
- **If given a GitHub PR URL (or active PR tab):**
  1. Try `gh pr view <num> --json title,state,headRefName,reviews,comments,statusCheckRollup` and `gh api repos/<owner>/<repo>/pulls/<num>/comments --paginate` (plus `gh run view <id> --log-failed` for any failing check).
  2. If `gh` fails (e.g., local TLS or auth error), delegate a read-only inspection of the PR page and any failing GitHub Actions job logs to the `browser` subagent to extract every inline comment, review summary, and exact CI error message with file/line numbers.
  3. **Verify the local branch matches the PR's head branch** (`git branch --show-current`) before editing; check out the PR's head branch if different.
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

### 5. Commit, push (when on a PR branch), and report
- Confirm `git branch --show-current` matches the PR's head branch and inspect `git diff --cached --name-only` so unrelated pre-staged files are not accidentally included.
- Stage only the fix files, commit with explicit pathspecs (`git commit -m "fix(<scope>): <concise summary>" -- <files>`), and run `git push` so CI re-runs automatically.
- Report a concise itemized summary of:
  1. Every review/CI issue fixed (with clickable file links).
  2. Any findings intentionally deferred (with rationale).
  3. Verification results and the pushed commit SHA (if pushed).
