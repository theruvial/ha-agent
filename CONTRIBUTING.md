# Contributing

Same workflow as Thea's Astrabot repo.

## Ask first

Agents keep working without asking for every step, but **ask Thea before every merge,
push or pull request**, and before anything that could damage `master`. Committing on a
branch needs no ask.

## Branches

Never commit to `master` directly. Every change gets its own branch off `master`, in its
own worktree:

```
git worktree add -b feature/x .claude/worktrees/x master
```

Name it `<type>/<short-topic>`:

| Type | For | Example |
|---|---|---|
| `feature/` | a new capability or tool | `feature/everyday-tools` |
| `fix/` | a bug or wrong behaviour | `fix/general-action-claims` |
| `docs/` | documentation only | `docs/merge-workflow` |
| `chore/` | config, defaults, dependencies, tooling | `chore/default-model-coder` |
| `refactor/` | restructuring with no behaviour change | `refactor/merge-modes` |
| `test/` | tests only | `test/web-paging` |

Topic: lowercase, words joined by hyphens, 2 to 4 words, no issue numbers or dates.
One topic per branch. If a change needs another unmerged branch, branch from that one and
merge them in order. (Branches made before 2026-11-25 use `feat/`; they keep their names.)

## Commits

- Subject line in the imperative, under about 72 characters, saying what changes:
  "Add time_in tool for time-zone conversion", not "updates".
- Body (optional) says why, and anything a reviewer would otherwise have to work out.
- Run the tests before every commit: `py -3.14 -m unittest discover -s tests`.

## Merging

Only after Thea says so, merge locally into `master` with a merge commit, then push:

```
git switch master
git merge --no-ff feature/x -m "Merge feature/x: <one-line summary>"
git push origin master
```

Then delete the branch (local and on GitHub) and its worktree:

```
git branch -d feature/x
git push origin --delete feature/x
git worktree remove .claude/worktrees/x
```

Merge only when the tests pass. GitHub pull requests are optional; pushing the merge
closes any that are open for the branch.

## Never commit

- `HA_TOKEN` or any other token or password, even in a test or an example. Use `.env`
  (git-ignored) or an environment variable.
- Anything that talks to the real house in tests: use `tests/fake_ha.py`.
