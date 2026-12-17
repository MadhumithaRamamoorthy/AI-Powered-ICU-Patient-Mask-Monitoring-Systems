# ICU GUARD AI — Hospital Oxygen Mask Monitoring Command Center

Hospital-grade ICU Oxygen Mask Monitoring Command Center integrating an existing **YOLO26 Roboflow Serverless Workflow** via a **FastAPI** backend, **SQLite** database, **WebSocket** real-time notification engine, **RBAC** staff authentication, and a clinical **React + TypeScript + Tailwind CSS** dashboard.

---

## Clinical Safety Notice
> **ICU GUARD AI provides supplementary visual monitoring only.** It does not replace bedside clinical assessment, nursing observation, or continuous pulse oximetry ($\text{SpO}_2$) monitoring. Alerts are never auto-resolved upon notification delivery—clinical acknowledgement and explicit staff resolution are required.

---

## Default Staff Accounts (Local RBAC Setup)

On first startup of an empty `users` table, 4 PBKDF2-SHA256 hashed staff accounts are seeded (zero fake patients or fake detections are seeded):

| Role | Username | Default Password | Capabilities |
| :--- | :--- | :--- | :--- |
| **Administrator** | `admin` | `Admin@123` | Staff accounts, alert routing & escalation rules, ICU beds, patient registration, full access |
| **Doctor** | `dr.sharma` | `Doctor@123` | Critical & high alerts, patient condition & history, acknowledge, clinical review notes, mark reviewed/resolved |
| **Nurse** | `nurse.priya` | `Nurse@123` | Critical, high & medium alerts, assigned patients, acknowledge, bedside response status, corrective actions, resolve |
| **Caretaker** | `care.ravi` | `Care@123` | Assigned low/medium care notifications & verification tasks, acknowledge, task updates, mark tasks completed |

*(Administrators can create new accounts, edit preferences, and enable/disable accounts in **Staff & Routing**.)*

---

## Windows Startup Instructions

### Option A: One-Command Launchers
1. **Production Single-Origin Server (FastAPI serving compiled React `frontend/dist` on port 8000):**
   ```powershell
   .\start_production.ps1
   ```
   Open **http://127.0.0.1:8000** (accessible on LAN via your host IP on port `8000`).

2. **Development Servers (2 Terminals):**
   ```powershell
   .\start_backend.ps1
   .\start_frontend.ps1
   ```
   Open **http://localhost:5173** in your browser.

### Option B: Docker / Cloud Deployment (Render, Railway, Fly.io)
- **Docker Compose:**
  ```powershell
  docker compose up --build -d
  ```
- **Render Blueprint:** Push the repository (`.gitignore` excludes `backend/.env` so secrets are never committed) and deploy using [render.yaml](file:///c:/Users/karth/OneDrive/Desktop/Datset/icu-guard-ai/render.yaml), setting `ROBOFLOW_API_KEY` in the cloud dashboard environment variables.

### Option B: Manual Commands
```powershell
# Backend
cd backend
.\.venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000 --reload

# Frontend
cd frontend
npm run dev
```

---

## Key Modules & Endpoints

- **ICU Command Center (`/api/dashboard/stats`):** 10 real-time KPIs + ICU Patient Bed Monitoring Matrix + Detection Distribution Chart + Recent Activity (strictly computed from SQLite).
- **Alert Management Centre (`/api/alerts`, `/api/alerts/{id}/*`):** Real alerts generated from qualifying YOLO26 detections (`partially_covered` -> `medium`, `displaced` -> `high`, `removed` -> `critical`, `uncertain` -> `verification`), role-based routing, acknowledgement, staff assignment, notes, explicit resolution, critical escalation monitor, and full audit trail (`alert_action_history`).
- **Real-Time Notifications (`/api/notifications`, `WS /api/ws/notifications`):** In-app notification drawer, unread badge, browser Notifications API (after permission), critical alert audio chime with mute toggle, and external adapter readiness status (`SMS`, `WhatsApp`, `Email` report `not_configured` unless real credentials exist in `backend/.env`).
- **Patients & ICU Beds (`/api/patients`, `/api/beds`):** Register ICU rooms/beds and patients, assign doctors/nurses/caretakers, and clearly separate configured metadata from verified YOLO26 predictions.
- **Image, Video & Live Monitoring (`/api/analyze/image`, `/api/analyze/video`, `/api/analyze/frame`):** Preserved Roboflow Serverless YOLO26 integration with credit-exhausted Demo/Preview fallback and zero automatic paid retries.
