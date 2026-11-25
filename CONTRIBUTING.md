# Contributing

## Branches

`master` only changes through a merged pull request. Never commit to it directly.

Every change gets its own branch off `master`, named `<type>/<short-topic>`:

| Type | For | Example |
|---|---|---|
| `feat/` | a new capability or tool | `feat/everyday-tools` |
| `fix/` | a bug or wrong behaviour | `fix/general-action-claims` |
| `docs/` | documentation only | `docs/branch-conventions` |
| `chore/` | config, defaults, dependencies, tooling | `chore/default-model-coder` |
| `refactor/` | restructuring with no behaviour change | `refactor/merge-modes` |
| `test/` | tests only | `test/web-paging` |

Topic: lowercase, words joined by hyphens, 2 to 4 words, no issue numbers or dates.
One topic per branch. If a change needs another unmerged branch, branch from that one
and say so in the PR ("based on #N"); retarget it to `master` once that one merges.

## Commits

- Subject line in the imperative, under about 72 characters, saying what changes:
  "Add time_in tool for time-zone conversion", not "updates".
- Body (optional) says why, and anything a reviewer would otherwise have to work out.
- Run the tests before every commit: `py -3.14 -m unittest discover -s tests`.

## Pull requests

- One branch, one PR, titled like a commit subject.
- The description says what changed, why, and how it was tested.
- Merge only when the tests pass. Delete the branch after it merges.

## Never commit

- `HA_TOKEN` or any other token or password, even in a test or an example. Use `.env`
  (git-ignored) or an environment variable.
- Anything that talks to the real house in tests: use `tests/fake_ha.py`.
