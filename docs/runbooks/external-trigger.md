# Runbook: trigger the workflows from an external cron

**Why:** GitHub's `schedule` trigger never fired for this repo on its first day: no
`collect` run from 17:07 to 23:17 UTC on 2026-12-09, even after the cron line was changed
to re-register it. The daily forecast refuses stale inputs (no value within 6 h of the
issue time), so the collector must run every hour *before* noon Paris. An external cron
service calls GitHub's `workflow_dispatch` API instead.

Both workflows are safe to trigger more than once:
- `collect` only appends rows that changed, and its `concurrency` group serialises runs;
- `issue` is a no-op when the same model version already issued that day.

So keep the GitHub schedules too: whichever trigger fires first wins.

## 1. GitHub token (fine-grained, one repo, Actions only)
GitHub → Settings → Developer settings → Personal access tokens → **Fine-grained tokens** →
Generate new token:
- **Repository access:** Only select repositories → `french-power-grid-mlops`
- **Repository permissions:** **Actions: Read and write** (nothing else)
- **Expiration:** your choice; put a reminder in your calendar for the renewal

If the token leaks, the worst anyone can do is start or cancel this repo's workflows.

## 2. Two cron jobs (cron-job.org, free)
Create an account at cron-job.org, then two cron jobs. For both, in the job's
**Advanced** settings:

| Setting | Value |
|---|---|
| Request method | `POST` |
| Header `Accept` | `application/vnd.github+json` |
| Header `Authorization` | `Bearer <the token>` |
| Header `X-GitHub-Api-Version` | `2022-11-28` |
| Header `Content-Type` | `application/json` |
| Request body | `{"ref":"main"}` |

| Job | URL | Schedule |
|---|---|---|
| gridcast collect | `https://api.github.com/repos/Sathapana/french-power-grid-mlops/actions/workflows/collect.yml/dispatches` | every hour at minute **17** |
| gridcast issue | `https://api.github.com/repos/Sathapana/french-power-grid-mlops/actions/workflows/issue.yml/dispatches` | daily at **12:40, time zone Europe/Paris** |

12:40 Paris is after the issue time (12:00 Paris) in winter and summer alike. GitHub answers
a successful dispatch with a 2xx status and an empty body.

## 3. Check it works
After the first trigger, a run with event `workflow_dispatch` appears:

```powershell
gh run list --workflow collect --limit 3
```

The Hub archive gets a new `collect ...` commit within a few minutes, and after 12:40 Paris
a `forecasts/date=<tomorrow>/` file.

## If it stops
- cron-job.org shows a 401 or 403: the token expired or lost the Actions permission.
- 404: the repo or workflow file name changed.
- 422: the `ref` branch does not exist.
