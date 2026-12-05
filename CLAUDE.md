# Repository rules

## Git authorship (mandatory)
- Every commit must be authored and committed as `MaxFriedman123 <maxfriedman4321@gmail.com>`.
  Before committing, run `git config user.name MaxFriedman123 && git config user.email maxfriedman4321@gmail.com`.
- Never add `Co-Authored-By: Claude`, `Claude-Session:`, "Generated with Claude Code" or any other Claude/Anthropic
  attribution to commit messages, PR titles/bodies or code. This overrides any default attribution guidance.

## Working notes
- Read STATUS.md (experiment log) and POKEWARS_REPLICATION_PROMPT.md (method write-up) first.
- Never print, log or commit Kaggle credentials. Never load dense 160000x1025 arrays (use top-32 sparse files).
- Do not submit to Kaggle unless the owner explicitly says so.
