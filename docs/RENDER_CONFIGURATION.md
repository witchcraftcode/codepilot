# Render configuration and release procedure

Set these variables on the Render backend service. Values for credentials must be generated or copied into Render's secret store; never commit them.

## Required environment variables

| Variable | Render value or requirement |
| --- | --- |
| `APP_ENV` | `production` |
| `DEBUG` | `false` |
| `JWT_SECRET` | Unique random secret, at least 32 characters |
| `DATABASE_URL` | Neon connection string. The app accepts `postgres://`, `postgresql://`, or `postgresql+asyncpg://` and normalizes to SQLAlchemy asyncpg. Neon TLS is enforced. |
| `DATABASE_CONNECT_TIMEOUT_SECONDS` | Asyncpg connect and SQLAlchemy pool checkout bound, default `20`, valid range `1`–`60` seconds |
| `REDIS_URL` | Reachable Redis URL |
| `QDRANT_URL` | Reachable Qdrant HTTPS endpoint |
| `QDRANT_COLLECTION` | Explicit collection for the current application phase; confirm the actual deployed legacy collection before migration, then switch to `codepilot_gemini_3072` only after migration validation |
| `GITHUB_CLIENT_ID` | GitHub OAuth application client ID |
| `GITHUB_CLIENT_SECRET` | GitHub OAuth application secret |
| `GITHUB_REDIRECT_URI` | `https://codepilot-j8ex.onrender.com/api/v1/auth/callback` (must match GitHub OAuth app settings) |
| `LLM_PROVIDER` | `gemini` |
| `LLM_MODEL` | `gemini-3.5-flash-lite` |
| `EMBEDDING_PROVIDER` | `gemini` |
| `EMBEDDING_MODEL` | `gemini-embedding-001` |
| `VECTOR_DIMENSION` | `3072`; must match the Gemini target collection |
| `GOOGLE_API_KEY` | Required by Gemini LLM and embedding calls; keep in Render's secret store |
| `CORS_ORIGINS` | JSON/list of trusted frontend origins |

The supported runtime profile is Gemini only. Do not set OpenAI, Anthropic, Ollama, BGE, Nomic, or Voyage provider values; configuration validation rejects them. The local `.env.example` Qdrant collection value is only for a fresh local setup and is not evidence of the deployed collection name or dimension. No production collection name or legacy vector dimension is assumed here.

Useful optional variables include `HEALTH_CHECK_TIMEOUT_SECONDS` (default `2`), `STARTUP_DEPENDENCY_TIMEOUT_SECONDS` (default `10`), `QDRANT_API_KEY`, `CACHE_TTL_SECONDS`, `DATABASE_ECHO`, `LOG_LEVEL`, `LANGSMITH_API_KEY`, `LANGSMITH_TRACING`, `LANGSMITH_PROJECT`, `OTEL_EXPORTER_ENDPOINT`, and `OTEL_SERVICE_NAME`. Qdrant startup checks connectivity with a finite request timeout and does not require the configured collection to exist. PostgreSQL startup gets a separate budget of `DATABASE_CONNECT_TIMEOUT_SECONDS + 5` seconds. Render supplies `PORT`; the Docker command uses it.

## Gemini embedding migration and cutover

The migration service always writes to `codepilot_gemini_3072` with `gemini-embedding-001` at dimension 3072. It does not infer or read the legacy profile from repository defaults. Before running the migration CLI, independently confirm the deployed legacy collection name and set both `GEMINI_MIGRATION_LEGACY_COLLECTION` and `QDRANT_COLLECTION` to that exact same value for the migration process. The CLI rejects a missing value, a mismatch, or `codepilot_gemini_3072` as the legacy runtime collection. The legacy collection name is intentionally not documented here because Render's deployed value has not been verified.

Keep the currently deployed legacy application and its confirmed provider, model, dimension, and collection configuration running as a compatible profile during backfill, reconciliation, and validation. Run the Gemini migration CLI as a separate process with Gemini credentials and the independently confirmed legacy collection supplied only for its collision guard; its writes remain fixed to `codepilot_gemini_3072`. Do not deploy this Gemini-only application configuration pointed at the legacy collection, because the legacy vector dimension and embedding model have not been confirmed. After validation and retrieval-quality approval, switch the application provider, model, dimension, and collection together to the validated Gemini profile and `codepilot_gemini_3072`. Do not copy the local `.env.example` collection value into Render before validation.

## Rollback after cutover

Legacy catch-up is disabled. If rollback is needed after the application has written to the Gemini collection, first pause indexing and other Qdrant writes and drain in-flight work. Record the source revision and reconcile additions, modifications, and deletions made since cutover into the legacy collection using the independently confirmed legacy provider, model, dimension, and collection. Verify that reconciliation and retrieval before restoring the last known-good application build and its matching legacy profile. Do not switch back to the old collection while it is stale; if the legacy profile cannot be confirmed or the changed files cannot be reconciled, keep writes paused and do not perform the rollback switch. No automatic legacy catch-up path is enabled by this migration.

For Neon, use the dashboard's connection string and preferably select its pooled endpoint for this multi-connection web service. Both direct and pooled endpoint URLs are accepted; the topology currently configured on Render has not been inspected. Neon connection strings use TLS; common `sslmode=require` query parameters are translated to asyncpg's `ssl=require`, and Neon hostnames without an explicit TLS parameter are upgraded to `ssl=require`. Current asyncpg does not implement SCRAM channel binding, so a `channel_binding` parameter included in Neon URLs is removed during normalization; TLS remains required. If channel binding is a deployment requirement, use a driver that supports it. Do not choose direct versus pooled based only on this code: confirm the configured endpoint in Render/Neon and account for the app's per-process SQLAlchemy pool (`pool_size=10`, `max_overflow=20`) against direct endpoint connection limits. See [Neon connection pooling](https://neon.com/docs/connect/connection-pooling) and [Neon connection strings](https://neon.com/docs/connect/connect-from-any-app).

## Schema migration

Schema creation no longer runs during web-process startup. The backend includes an Alembic baseline, and future schema changes must be committed as explicit revisions. Run a single migration command in a controlled release step, not in every web worker:

```sh
cd backend
alembic upgrade head
```

For a fresh database, this creates the current model tables. The baseline uses SQLAlchemy metadata with `checkfirst=True`, so it creates missing tables/indexes and does not drop data; it is not a substitute for migrations that alter existing columns or constraints. Before using it against an existing database, take a backup and compare the live schema to current models. If the live schema already matches the baseline, record the baseline without executing it:

```sh
cd backend
alembic stamp 0001_baseline
alembic upgrade head
```

Do not stamp an unverified schema. Do not run `alembic upgrade` concurrently from multiple workers. The existing Render database was not modified or inspected with credentials, so schema parity and migration safety remain unverified.

## Review execution limitation

Reviews currently run through FastAPI `BackgroundTasks`. Their state and output are stored in PostgreSQL, but queued work itself is not durable: a Render restart can terminate a review. The worker commits its `running` claim before executing the graph, ignores duplicate deliveries once claimed, and marks cooperative cancellation or execution errors `failed`. A periodic recovery check fails `pending` rows older than 30 minutes; startup recovery also fails `running` rows older than 30 minutes. Because there is no heartbeat or durable queue, a concurrent deployment can misclassify a legitimate review running on another instance if it exceeds that age. Deployments should drain traffic and avoid restarting during active reviews. Use a durable queue with worker leases and retries before promising restart-safe execution or scaling review workers across instances.

## Safe verification after an authorized deploy

Check `GET /health` for process liveness and `GET /ready` for bounded PostgreSQL, Redis, and Qdrant reachability. Then use a dedicated test account and repository to verify OAuth, owned-repository access, one persisted review ID, terminal state, report/log uniqueness, and provider results. Avoid repeated or load-generating reviews. No deployment, secret changes, or production database commands were performed in this audit.
