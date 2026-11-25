# Contributing

Thea's workflow for all her repos: a branch per change, merged through a GitHub pull request.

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
base its pull request on that branch ("based on #N"); retarget it to `master` once that one
merges. (Branches made before 2026-11-25 use `feat/`; they keep their names.)

## Commits

- Subject line in the imperative, under about 72 characters, saying what changes:
  "Add time_in tool for time-zone conversion", not "updates".
- Body (optional) says why, and anything a reviewer would otherwise have to work out.
- Run the tests before every commit: `py -3.14 -m unittest discover -s tests`.

## Pull requests

`master` only changes through a merged pull request.

- Push the branch and open one pull request for it, titled like a commit subject. The
  description says what changed, why, and how it was tested.
- Merge only when the tests pass and Thea says so, with a merge commit, deleting the branch:

```
gh pr merge <number> --merge --delete-branch
```

Then remove the worktree (`git worktree remove .claude/worktrees/x`) and update local
`master` (`git switch master && git pull --ff-only`).

## Never commit

- `HA_TOKEN` or any other token or password, even in a test or an example. Use `.env`
  (git-ignored) or an environment variable.
- Anything that talks to the real house in tests: use `tests/fake_ha.py`.
