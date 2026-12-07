# NitiRAG web

React + Vite + TypeScript front end. Talks only to the gateway (`POST /api/chat/stream`, fallback `/api/chat`); see `docs/api-contract.md`.

## Dev
```bash
cp .env.example .env     # set VITE_API_BASE_URL (e.g. http://localhost:8080)
npm install
npm run dev
npm test -- --run
npm run typecheck
```

`VITE_*` variables are embedded in the public bundle. Never put API keys or secrets in them.

## Build
```bash
npm run build    # outputs dist/
npm run preview
```

## Deploy to Vercel
1. Import the repo, set **Root Directory** to `apps/web` (framework preset: Vite).
2. Add env var `VITE_API_BASE_URL` = public gateway URL (no trailing slash).
3. Deploy. `vercel.json` rewrites all routes to `index.html`.
4. Make sure the gateway's CORS allow-list includes the Vercel domain.
