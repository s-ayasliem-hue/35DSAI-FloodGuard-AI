# FloodGuard AI (35DSAI)

**AI/ML-based Flood Forecasting & Early Warning Platform**  
Individual Graduation Project — Aya Selim Elgendy (202202258)  
Zewail City of Science, Technology and Innovation | Fall 2026

## Overview
FloodGuard AI provides 1–3 day river discharge forecasts with uncertainty intervals, SHAP-based feature explanations, and threshold-based alert generation.

## System Architecture
- **Frontend (C-01):** Next.js, TypeScript, Tailwind CSS, Leaflet/Mapbox
- **Backend API (C-02):** Python 3.11, FastAPI, Pydantic, JWT/RBAC
- **Alert & Evaluation Engine (C-03):** Threshold evaluation & CSV/PDF reporting
- **AI Inference & XAI (C-04):** LightGBM (Quantile), TFT, TreeSHAP
- **Data Pipeline (C-05):** CAMELS-US, USGS Extremes, NASA GPM IMERG, Copernicus GloFAS
- **Database (C-06):** PostgreSQL 16 + PostGIS 3.4
