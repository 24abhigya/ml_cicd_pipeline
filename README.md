# CI/CD Pipeline for ML Deployment

A reference project that takes a scikit-learn model from `git push` to a
running container — automated linting, multi-version tests, multi-stage
Docker build, and image publish, all wired through GitHub Actions.

The model itself is intentionally simple (logistic regression on the
breast-cancer dataset) so the focus stays on the pipeline.

## What's automated

| Stage | Tool | Trigger |
|---|---|---|
| Lint + format check | `ruff` | every push / PR |
| Unit + API tests | `pytest` (Python 3.11 & 3.12) | every push / PR |
| Coverage report | `pytest-cov` (artifact) | every push / PR |
| End-to-end smoke test | gunicorn + curl against `/health`, `/ready`, `/predict` | every push / PR |
| Multi-stage image build | `docker/build-push-action` with GHA cache | every push / PR |
| Image publish to GHCR | `docker/login-action` + tags from branch/SHA/semver | push to `main` / tags |
| Image smoke test | `docker run` + curl `/health` | pull request |

## Project layout

```
ml_cicd_pipeline/
|-- .github/workflows/
|   |-- ci.yml              # lint, test, smoke
|   `-- docker.yml          # build, push, smoke the image
|-- app/
|   |-- __init__.py         # Flask app factory
|   |-- api.py              # routes: /, /health, /ready, /metadata, /predict
|   |-- model.py            # Classifier wrapper + singleton
|   `-- schemas.py          # request validation
|-- tests/
|   |-- conftest.py         # session-scoped trained model + Flask client
|   |-- test_api.py
|   `-- test_model.py
|-- train_model.py          # trains and writes models/model.joblib
|-- wsgi.py                 # gunicorn entry point
|-- Dockerfile              # multi-stage: builder trains, runtime serves
|-- requirements.txt        # runtime
|-- requirements-dev.txt    # adds pytest, ruff
|-- pyproject.toml          # ruff + pytest config
`-- Makefile
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python train_model.py              # writes models/model.joblib
pytest                             # full test suite
gunicorn -w 2 --bind 0.0.0.0:8000 wsgi:application
```

Or with the Makefile:

```bash
make install
make train
make test
make run
```

## Hitting the API

```bash
curl -s http://localhost:8000/health
# {"status":"ok"}

curl -s http://localhost:8000/metadata | python -m json.tool

curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features":[14.0, 20.0, 90.0, 600.0, 0.1, 0.1, 0.1, 0.05, 0.18, 0.06]}'
```

Both payload shapes are accepted:

```json
{ "features": [14.0, 20.0, 90.0, 600.0, 0.1, 0.1, 0.1, 0.05, 0.18, 0.06] }
```

```json
{ "features": {
    "mean_radius": 14.0,
    "mean_texture": 20.0,
    "mean_perimeter": 90.0,
    "mean_area": 600.0,
    "mean_smoothness": 0.1,
    "mean_compactness": 0.1,
    "mean_concavity": 0.1,
    "mean_concave_points": 0.05,
    "mean_symmetry": 0.18,
    "mean_fractal_dimension": 0.06
}}
```

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Service banner + endpoint index |
| GET | `/health` | Liveness — process is up (used by Docker `HEALTHCHECK`) |
| GET | `/ready` | Readiness — model loaded; returns 503 if not |
| GET | `/metadata` | Feature names, classes, persisted training metrics |
| POST | `/predict` | Returns `{label, label_index, confidence, probabilities}` |

## Docker

The Dockerfile is two-stage:

1. **builder** — installs deps, runs `train_model.py`, produces `models/model.joblib`.
2. **runtime** — slim image with only runtime deps, copies the model artifact
   from the builder, runs as a non-root user, exposes a `HEALTHCHECK`.

```bash
docker build -t ml-cicd-pipeline:local .
docker run --rm -p 8000:8000 ml-cicd-pipeline:local
```

## CI/CD details

### `ci.yml`
- `lint` job runs `ruff check` and `ruff format --check`.
- `test` job runs the full pytest suite on Python 3.11 and 3.12 with
  coverage, uploads `coverage.xml` as an artifact.
- `smoke` job trains the model, boots gunicorn, and curls `/health`,
  `/ready`, and `/predict` to catch regressions that pure unit tests miss.
- All jobs use pip caching keyed off `requirements*.txt`.

### `docker.yml`
- Uses `docker/setup-buildx-action` + `cache-from/to: type=gha` so layer
  cache survives across runs.
- Tags via `docker/metadata-action`: branch name, PR ref, short SHA,
  semver from tags, and `latest` on the default branch.
- On PRs: builds and runs the image locally, hits `/health`. Doesn't push.
- On pushes to `main` / version tags: pushes to **GHCR**
  (`ghcr.io/<owner>/<repo>`) using the workflow's `GITHUB_TOKEN`.

To pull the published image:

```bash
docker pull ghcr.io/<owner>/<repo>:latest
```

## Local lint & format

```bash
ruff check .
ruff format .
```

## Why this layout

- **Multi-stage Dockerfile** — train once during build, ship a slim image
  that doesn't carry build tools or training data.
- **Non-root user** — defense in depth at runtime.
- **`/health` vs `/ready`** — Kubernetes/Docker convention; readiness flips
  to 503 if the model artifact is missing so traffic can be held off until
  the deploy is sound.
- **Pinned versions** — reproducible builds; CI failures point to your
  code, not a transitive dep that drifted overnight.
- **Singleton classifier** — model loads once at boot, not per-request.
