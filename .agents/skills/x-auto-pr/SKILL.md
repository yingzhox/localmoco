---
name: x-auto-pr
description: "Verify changes, commit and push a feature branch, and automatically create a GitHub Pull Request formatted with the repo's /pr skill (falling back to the browser subagent if gh CLI fails)."
---

Automates end-to-end PR creation for the current work using the repository's `/pr` template.

## Procedure

### 1. Load the `/pr` template
Read `.agents/skills/pr/SKILL.md` so the PR body follows the exact `## Summary`, `## Evidence`, and `## Merge Danger` structure.

### 2. Inspect branch, committed diff, and working tree
Run `git status -sb`, `git branch --show-current`, `git diff --name-only main...HEAD`, and `git diff --cached --name-only`:
- **Never push directly to `main` or `master`.** If currently on `main`, create a descriptive feature branch (`feat/...`, `fix/...`, `chore/...`) first.
- Review modified, already-staged, committed-on-branch, and untracked files carefully. Stage **only** files belonging to the current task—leave unrelated untracked scratch files, local notes, or unrelated assets unstaged unless the user explicitly asked to include them.

### 3. Run required verification checks
Before committing or pushing, run the checks for every area touched across both the working tree and `git diff --name-only main...HEAD`:
- If Rust files (`crates/`, `Cargo.toml`, `deny.toml`) changed:
  ```bash
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  cargo test --workspace
  ```
- If macOS Swift files (`apps/macos/`) changed:
  ```bash
  swift build --package-path apps/macos
  swift build -c release --package-path apps/macos
  ```
Stop and fix any failure before creating the PR.

### 4. Commit and push
Verify `git diff --cached --name-only` contains no unrelated pre-staged files, then commit with explicit pathspecs (`git add <files> && git commit -m "<conventional commit title>" -- <files>`) and run `git push -u origin <branch>` as its own command (never chained with `gh` on the same command line).

### 5. Draft the PR title and `/pr` body
- **Title**: concise conventional commit style (under ~72 chars).
- **Body**: follow `.agents/skills/pr/SKILL.md` strictly:
  - `## Summary`: compact `diff` file tree, call/component tree, or `mermaid` diagram showing what changed.
  - `## Evidence`: concrete before/after test, build, or benchmark output.
  - `## Merge Danger`: `**Door:**` (`two-way` or `one-way`) + `**Blast Radius:**` (`low`/`medium`/`high` + 1–2 line rationale).

### 6. Create the PR on GitHub (never merge)
1. Try `gh pr create --base main --head <branch> --title "..." --body "..."` first.
2. If `gh` fails (for example, due to a local TLS certificate or auth error), delegate creating the PR to the `browser` subagent at `https://github.com/<owner>/<repo>/compare/main...<branch>` with the exact title and body. Instruct the subagent to click **Create pull request** and **never** merge.
3. Return the created PR URL, PR number, branch name, and commit SHA to the user.
