# CardioFusion client

The web workspace for [CardioFusion-XAI](../README.md): sign-in, evidence upload, report history and assessment review.

## Stack

Next.js 16 (App Router, React Compiler) · React 19 · TypeScript · Tailwind CSS 4 · Clerk · lucide-react

## Prerequisites

- Node.js 20.19 or newer
- A Clerk application
- The [server](../server/README.md) running, for anything behind sign-in

## Setup

```powershell
cd client
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# edit .env before continuing
npm install
npm run dev
```

Open `http://localhost:3000`.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | Yes | Clerk publishable key |
| `NEXT_PUBLIC_SERVER_URL` | Yes | Express API base URL (default `http://localhost:4000`). Must match the server's `PORT` |
| `CLERK_SECRET_KEY` | No | Only needed for server-side Clerk features |

`NEXT_PUBLIC_*` values are visible in the browser. Never put secrets in them. Restart the dev server after changing them.

## Scripts

| Command | Description |
|---|---|
| `npm run dev` | Development server |
| `npm run build` | Production build |
| `npm run start` | Serve the production build |
| `npm run lint` | ESLint |

## Routes

| Route | Page |
|---|---|
| `/` | Landing page |
| `/about` | About |
| `/contact` | Contact |
| `/dashboard` | Overview of the latest assessment |
| `/dashboard/upload` | New assessment |
| `/dashboard/history` | Past reports |
| `/dashboard/analysis` | Detailed results and explanations |
| `/dashboard/settings` | Profile settings |

## Structure

```text
client/
├── public/                 Static assets
├── src/app/
│   ├── layout.tsx          Root layout, fonts, Clerk provider
│   ├── page.tsx            Home route
│   ├── landing.tsx         Landing page
│   ├── workspace.tsx       Dashboard, upload, history, analysis, settings
│   ├── globals.css         Styles
│   ├── about/page.tsx
│   ├── contact/page.tsx
│   └── dashboard/          Routes that render the workspace
├── .env.example
├── next.config.ts
├── eslint.config.mjs
├── postcss.config.mjs
├── tsconfig.json
└── package.json
```

---

<p align="center">Made with ❤️ by <b>Harshit</b></p>
