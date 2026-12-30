# Lacuna Web

The Vite/React prototype uses schema-shaped mock data from
`src/api/mockData.ts`. All screens read through `src/api/client.ts`. No UI
action currently calls Lacuna's runtime, database, or generated tools.

```bash
npm install
npm run dev
npm run typecheck
npm run lint
npm run build
```

The typed FastAPI contract lives in `src/agent_harness/web/` at the repository
root. Runtime-backed routes currently return `501 Not Implemented`.
