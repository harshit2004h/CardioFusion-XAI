# CardioFusion server

The API layer of [CardioFusion-XAI](../README.md). It authenticates users with Clerk, stores uploads in Cloudinary, calls the [ML service](../ml-service/README.md) and saves reports in PostgreSQL.

## Stack

Express 5 · TypeScript · Prisma 7 · PostgreSQL · Clerk · Cloudinary · Multer · Gemini · Vitest

## Prerequisites

- Node.js 20.19 or newer
- PostgreSQL
- Clerk application and Cloudinary account
- The ML service running on `http://localhost:3002`

## Setup

```powershell
cd server
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# edit .env before continuing
npm install
npm run prisma:generate
npm run prisma:deploy
npm run dev
```

The API runs at `http://localhost:4000`.

## Environment variables

| Variable | Required | Default | Description |
|---|---|---|---|
| `PORT` | No | `4000` | HTTP port |
| `CLIENT_URL` | No | `http://localhost:3000` | Allowed CORS origin |
| `DATABASE_URL` | Yes | | PostgreSQL connection string |
| `CLERK_PUBLISHABLE_KEY` | Yes | | Clerk publishable key |
| `CLERK_SECRET_KEY` | Yes | | Clerk secret key |
| `CLOUDINARY_CLOUD_NAME` | Yes | | Cloudinary cloud name |
| `CLOUDINARY_API_KEY` | Yes | | Cloudinary API key |
| `CLOUDINARY_API_SECRET` | Yes | | Cloudinary API secret |
| `ML_SERVICE_URL` | No | `http://localhost:3002` | FastAPI base URL |
| `ML_EXPLAIN` | No | `true` | Request per-modality explanations |
| `GEMINI_API_KEY` | No | | Used for recommendations if the ML service returns none |
| `GEMINI_MODEL` | No | `gemini-3.8-flash` | Primary Gemini model |
| `GEMINI_FALLBACK_MODELS` | No | `gemini-flash-latest,gemini-flash-lite-latest` | Comma-separated fallbacks |

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Watch mode with `tsx` |
| `npm run build` | Compile TypeScript to `dist/` |
| `npm run start` | Run the compiled server |
| `npm test` | Run Vitest |
| `npm run prisma:generate` | Generate the Prisma client |
| `npm run prisma:migrate` | Create and apply a migration in development |
| `npm run prisma:deploy` | Apply checked-in migrations |

## API

All `/api` routes require a Clerk session.

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Liveness (no authentication) |
| `GET` | `/api/profile` | Current user's profile |
| `PATCH` | `/api/profile` | Update `username`, `firstName`, `lastName`, `phone`, `address` |
| `GET` | `/api/reports` | Latest 20 reports |
| `POST` | `/api/reports` | Upload files and run an assessment |
| `GET` | `/api/reports/:id` | One report |

### Uploading a report

`POST /api/reports` takes `multipart/form-data` with an optional `label` and at least one file field. Each file can be up to 50 MB.

| Field | Files | Extensions |
|---|---|---|
| `biomarkers` | 1 | `.pdf` `.jpg` `.jpeg` `.png` |
| `ecg` | 1, or a `.dat` + `.hea` pair with the same base name | `.dcm` `.dicom` `.dat` `.hea` `.csv` `.edf` |
| `echo` | 1 | `.avi` `.mp4` `.dcm` `.dicom` |

Report status is `PROCESSING`, `COMPLETED`, `PARTIAL` or `FAILED`. The ML request times out after 5 minutes.

## Data model

| Model | Holds |
|---|---|
| `User` | Clerk ID, email and profile fields |
| `Report` | Status, label, modalities, ML result, recommendations and error message |

The schema is in [schema.prisma](schema.prisma).

## Structure

```text
server/
├── prisma/migrations/       SQL migrations
├── src/
│   ├── index.ts             App entry, CORS, auth, error handling
│   ├── config.ts            Environment configuration
│   ├── db.ts                Prisma client
│   ├── middleware/profile.ts
│   ├── routes/              profile.ts, reports.ts
│   ├── services/            cloudinary.ts, gemini.ts, ml.ts, ml.test.ts
│   └── types/express.d.ts
├── .env.example
├── schema.prisma
├── prisma.config.ts
├── tsconfig.json
└── package.json
```

---

<p align="center">Made with ❤️ by <b>Harshit</b></p>
