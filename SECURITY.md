# Security

The main asset to protect is the **OpenAI API key** (leak = someone else spends your money). This file is the threat model and the checklist.

## Where the key lives

| Place | Holds the key? | Why |
| --- | --- | --- |
| `services/rag-core` env on Railway | **Yes — the only place it is set** | Only service that serves OpenAI calls |
| `eval-runner` on Railway | References rag-core's variable (`${{rag-core.OPENAI_API_KEY}}`), never a copy | Private run-once evaluation job; no public domain; delete it when not evaluating if you prefer |
| `apps/gateway` | No — refuses to start if any `OPENAI_*` var is set | Public-facing; must never hold it |
| `apps/web` (Vercel) | No — `VITE_*` vars are bundled into public JS; a post-build check fails the build if a key-like string appears | Anything in the browser is public |
| Git repo | No — `.env` is gitignored, gitleaks runs in CI and as a pre-commit hook | Public repo |
| Logs / traces / error responses | No — secrets are `SecretStr`, loggers scrub `sk-…` patterns and tokens, errors returned to clients are generic | Logs get shared and screenshotted |
| LLM prompts | No — the key is never placed in a prompt, so prompt injection cannot extract it | |

## Threats and controls

| Threat | Control |
| --- | --- |
| Key committed to git | `.gitignore`, gitleaks CI job, gitleaks pre-commit hook, GitHub push protection |
| Key shipped to the browser | Key only in rag-core; web bundle check on every build |
| Direct calls to rag-core bypassing limits | rag-core has no public domain (Railway private network) **and** requires `X-Internal-Token` (constant-time compare, fails closed if unset) |
| Bill drain via the public demo | Per-IP rate limit, per-IP daily cap, global daily cap, concurrent-stream cap, question length cap, `max_tokens`, request timeouts, and a hard monthly budget in the OpenAI dashboard |
| Key leaked through logs or error messages | `SecretStr`, log scrubber, generic error messages, pino redaction |
| Vulnerable dependencies | Dependabot (npm, uv, GitHub Actions) |
| API surface discovery | FastAPI docs/OpenAPI disabled in production |

## Owner checklist (things only you can do)

- [ ] Create a **dedicated OpenAI project** for this demo and a key scoped to that project only — never reuse a personal/all-projects key.
- [ ] In that project, set a **monthly budget** (e.g. US$5–10) and restrict allowed models to the ones the app uses.
- [ ] Put `OPENAI_API_KEY` **only** in the rag-core service variables on Railway. Never paste it in chat, issues, screenshots, Vercel, or the gateway.
- [ ] Generate `INTERNAL_API_TOKEN` (`python -c "import secrets;print(secrets.token_urlsafe(48))"`) and set the **same value** on rag-core and gateway in Railway.
- [ ] rag-core on Railway: **no public domain**. Only the gateway gets a public URL.
- [ ] Set `CORS_ORIGIN` on the gateway to your exact Vercel domain.
- [ ] GitHub repo → Settings → Code security: make sure **Secret scanning** and **Push protection** are on.
- [ ] If a key is ever exposed: **revoke it immediately** in the OpenAI dashboard, create a new one, update Railway. Deleting the commit is not enough — the key must be rotated.

## Reporting

Open a private security advisory on this repository rather than a public issue.
