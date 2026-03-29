# QVP Web App Conversion Plan

## Architecture: Monolith + Queue

Single Python monolith with Redis-backed Celery task queue. Not microservices — pipeline stages are deeply coupled through shared Python objects and pyquran corpus.

```
Browser (React SPA)
    ↓ HTTPS
[Nginx] → CDN (Cloudflare/CloudFront)
    ↓ Proxy
[FastAPI web server] ↔ [PostgreSQL]
    ↓ Celery tasks
[Redis broker]
    ↓
[Celery worker pool]
  - CPU workers (Stages 1, 1.5, 3, 4)
  - GPU worker  (Stage 2 - Whisper)
    ↓
[S3 Object Storage] → [CDN signed URLs]
```

## Compute Requirements Per Job (90-min Taraweeh)

| Stage | Resource | GPU Time | CPU Time |
|---|---|---|---|
| 1+1.5 Audio | 4 CPU, 4GB RAM | — | 2-3 min |
| 2 Whisper (base) | T4 GPU, 4GB VRAM | 3-5 min | 25-40 min |
| 3 Ayah+DTW | 2 CPU, 2GB RAM | — | <1 min |
| 4 Frames (pipe) | 8 CPU, 16GB RAM | — | 15-20 min |
| 5 FFmpeg | 8 CPU or NVENC | 3-5 min (NVENC) | 20-30 min |
| **Total** | | **~45-65 min** | **~65-100 min** |

Client-side processing not feasible — Whisper requires CTranslate2/Python, Pillow not in browsers, FFmpeg requires native binary. Browser handles upload, config, review, download only.

## Hosting (AWS Recommended)

| Role | Instance | Cost |
|---|---|---|
| Web/API | t3.small | $16/mo |
| Database | RDS db.t3.small | $25/mo |
| Redis | cache.t3.micro | $12/mo |
| S3 + CDN | 100GB | $11/mo |
| **Always-on baseline** | | **~$65/mo** |
| GPU per job (Spot T4) | g4dn.xlarge | **~$0.04-0.08/job** |

At 1,000 jobs/month, GPU adds ~$50-80. Alternative GPU: RunPod ($0.14/hr T4) or Lambda Labs.

### Autoscaling Strategy

- One t3.small web server always-on
- GPU workers scale 0→N via Celery autoscaling + EC2 ASG driven by Redis queue depth
- GPU worker cold-start ~90s; pre-warm when job finishes Stage 1
- Spot instances for all workers with on-demand fallback

## Subscription Tiers

| | Free | Basic ($15/mo) | Pro ($49/mo) |
|---|---|---|---|
| Audio/month | 30 min | 120 min | 600 min |
| Max recording | 20 min | 90 min | 3 hours |
| Resolution | 720p | 1080p | 1080p |
| Themes | 3 built-in | All 8 | All + custom editor |
| Review mode | Auto only | Full manual | Full manual |
| Watermark | Yes | No | No |
| Transparent overlay | No | No | Yes |
| API access | No | No | Yes |
| Retention | 7 days | 30 days | 90 days |
| Priority | Low | Standard | High |

### Limit Enforcement

- Audio duration checked at upload time (pydub.duration_seconds)
- Resolution capped server-side in config builder
- Monthly usage tracked in `usage` table, checked before job creation
- Theme restriction enforced in theme selection API per tier

## Tech Stack

- **Frontend:** React + Vite + TypeScript
- **Backend:** FastAPI (async, typed, OpenAPI docs)
- **Queue:** Celery + Redis
- **Storage:** S3 + CloudFront signed URLs
- **Database:** PostgreSQL
- **Auth:** JWT (15min access + 30d HttpOnly refresh) + Stripe billing
- **Container:** Docker with pre-baked Whisper models and Arabic fonts (Amiri OFL-licensed)

## Database Schema

```sql
users (id, email, password_hash, tier, created_at, stripe_customer_id)
jobs (id, user_id, status, stage, created_at, updated_at, error_msg,
      input_s3_key, output_s3_keys[], config_json, duration_seconds,
      rakat_count, celery_task_id)
checkpoints (id, job_id, type, status, submitted_data_json, created_at, submitted_at)
usage (id, user_id, month, minutes_used, videos_produced)
```

## UX Flow

1. **Upload** — Drag-drop audio, direct-to-S3 via presigned PUT URL (bypasses app server)
2. **Configure** — Prayer type, rakat count, theme selection
3. **Process** — SSE-driven live stage progress (EventSource, no polling)
4. **Review** — Inline checkpoint panels (ported from Flask templates to React)
5. **Download** — Signed CloudFront URL (24-48h expiry), video player preview

Transparent video: Pro feature — user uploads base video, QVP renders ayah overlay with alpha channel.

## Frontend Components

```
App
  AuthPages (Login / Register / Forgot)
  Dashboard
    JobList
    NewJobWizard
      Step1: AudioUpload (drag-drop, presigned S3 PUT)
      Step2: JobConfig (rakat count, prayer type, theme)
      Step3: Processing (SSE-driven StageProgress)
        CheckpointPanel (conditionally renders review UIs)
          SegmentReviewTable  ← from review_segments.html
          AyahReviewTable     ← from review_ayahs.html
          ThemePicker         ← from theme_picker.html
      Step4: Download (signed S3 URLs)
  ThemeEditor (standalone, uses preview API)
  Settings (subscription, billing)
```

## Data Flow (Full Web Version)

1. Browser uploads audio directly to S3 via presigned PUT URL
2. Web server creates job in Postgres, publishes Celery task chain
3. Stage 1+1.5 (CPU worker): Downloads from S3, processes, uploads checkpoints back
4. Stage 2 (GPU worker): Downloads input + segments, runs Whisper, saves checkpoints, blocks for review if needed
5. User reviews segments in browser → POST to API → saves to S3 → publishes Redis resume event
6. Stage 3 (CPU worker): Runs ayah detection + DTW, blocks for review
7. Theme selection checkpoint
8. Stage 4+5 (pipe mode): Renders frames directly into FFmpeg, uploads MP4s to S3
9. User downloads via signed CloudFront URL

## Key Optimizations

- **Pipe mode render** (`compose_videos_pipe`): Streams frames directly into FFmpeg stdin — eliminates 13GB frame directory per job
- **Whisper model pre-baked** into Docker/AMI image — no HuggingFace download at job time
- **PyQuran corpus** loaded once at worker startup (Python module caching)
- **Presigned S3 uploads** bypass app server for large audio files

## Risk Assessment

| Risk | Severity | Mitigation |
|---|---|---|
| GPU Spot interruptions kill Whisper mid-job | High | Save partial output every 10 segments; resume from last |
| Pillow frame rendering is throughput ceiling | High | Parallelize with `multiprocessing.Pool` in Stage 4 |
| Users upload non-Quran audio | Medium | Pre-flight 30s language detection; reject if not Arabic |
| Checkpoint review timeout (user abandons) | Medium | 72h auto-approve, 7-day cancellation |
| Pipeline state desync (crash between S3 upload and DB update) | Medium | Update Postgres first, then S3; rollback on failure |
| 4K output (3840x2160) quadruples render time | Low | Defer to v2, ship Pro with 1080p only |

## Build Sequence (14 Weeks)

### Phase 1 — Core Infrastructure (Weeks 1-3)
- AWS account, VPC, security groups, S3 buckets with lifecycle policies
- PostgreSQL RDS + ElastiCache Redis
- Containerize pipeline as Docker image, verify full pipeline runs in container
- FastAPI skeleton with JWT auth
- Presigned S3 upload URL generation
- Celery + Redis broker, job state machine

### Phase 2 — Pipeline Web Adapter (Weeks 4-6)
- Refactor `pipeline.py` to accept S3 paths, publish progress events
- S3 download/upload wrappers per stage
- Wire Celery task chain
- Checkpoint blocking via Redis pub/sub
- SSE progress streaming endpoint
- Force `render_mode: pipe` in web config

### Phase 3 — Frontend (Weeks 7-9)
- React + Vite + TypeScript SPA
- Auth flow, direct-to-S3 upload with progress bar
- SSE-driven job progress view
- Port review_segments.html → SegmentReviewTable
- Port review_ayahs.html → AyahReviewTable
- Port theme_picker.html → ThemePicker with live preview
- Download page with video player

### Phase 4 — GPU Autoscaling (Week 10)
- Separate Celery worker queues: cpu_light, cpu_heavy, gpu
- GPU worker AMI with CUDA 12, PyTorch, faster-whisper
- EC2 ASG scaled by Redis queue depth (CloudWatch custom metric)
- Worker pre-warming on Stage 1 completion

### Phase 5 — Billing + Tier Enforcement (Weeks 11-12)
- Stripe integration (subscriptions, webhooks)
- Tier enforcement middleware
- Usage tracking + monthly reset
- Subscription management UI

### Phase 6 — Hardening (Weeks 13-14)
- Job timeout (kill after 4 hours)
- Retry with exponential backoff
- S3 lifecycle rules per tier retention
- Rate limiting (slowapi)
- Load testing with Locust (10 concurrent jobs)
