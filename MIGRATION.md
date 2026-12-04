# Migration Guide: face_recognition → InsightFace

## Why this migration is necessary

| Aspect | Old (`face_recognition`) | New (`InsightFace`) |
|---|---|---|
| Detection model | HOG (dlib) | SCRFD (deep-learning) |
| Recognition model | dlib ResNet (128-d) | ArcFace r100 (512-d) |
| Embedding dimension | **128** | **512** |
| Accuracy (LFW) | ~99.38% | ~99.82% |
| Speed (CPU, 640×480) | ~600 ms | ~150 ms |
| Model size | ~100 MB | ~340 MB (auto-downloaded) |
| Comparison metric | Euclidean distance (lower = better) | Cosine similarity (higher = better) |

The embeddings are **fundamentally incompatible** — a 128-d dlib vector
cannot be compared to a 512-d ArcFace vector.  **All previously
registered faces must be re-enrolled.**

---

## Step-by-step migration

### 1. Install the new dependencies

```bash
pip uninstall face_recognition face-recognition-models dlib   # remove old stack
pip install -r requirements.txt                               # install new stack
```

> **Note**: `insightface` will auto-download the `buffalo_l` model
> package (~340 MB) into the `.insightface_models/` directory on
> first run.  Make sure your server has a stable internet connection
> for this one-time download.

### 2. (Optional) GPU acceleration

If your server has an NVIDIA GPU:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

Then edit `face_engine.py` and change the providers line:

```python
# Before (CPU only)
providers=["CPUExecutionProvider"],

# After (GPU + CPU fallback)
providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
```

### 3. Clear all existing face registrations

Since old 128-d embeddings are incompatible with the new engine,
**wipe the `face_encoding` column** for all candidates in every
tenant database:

```sql
UPDATE tbl_candidates SET face_encoding = NULL;
```

This does **not** delete candidate records — it only removes the
stale embeddings so they can be re-registered.

### 4. Re-register all faces

Have every student re-submit their photo via the same
`POST /register_face` endpoint.  The new 512-d InsightFace embeddings
will be stored automatically.

Alternatively, if you have a folder of known face images per student,
you can batch-re-register using a script that calls
`POST /register_face` for each image.

### 5. Tune the similarity threshold (IMPORTANT)

The default threshold is **0.35** (cosine similarity).  This is a
conservative starting point.

To find the best threshold for your deployment:

1. Collect 20–50 attendance images where you know the ground truth.
2. Run `POST /mark_attendance` with `SIMILARITY_THRESHOLD = 0.20`
   (very lenient) and log the similarity scores for both correct and
   incorrect matches.
3. Plot a histogram or compute the Equal Error Rate (EER) point.
4. Set `SIMILARITY_THRESHOLD` in `config.py` to the value that
   balances false-accepts and false-rejects for your use case.

### 6. Verify before going live

```bash
# Start the server
uvicorn main:app --host 0.0.0.0 --port 8000

# Test registration (replace with real credentials)
curl -X POST http://localhost:8000/register_face \
  -F "name=Test Student" \
  -F "db_name=school_test" \
  -F "db_username=root" \
  -F "db_password=secret" \
  -F "user_id=1" \
  -F "file=@test_face.jpg"

# Test attendance
curl -X POST http://localhost:8000/mark_attendance \
  -F "db_name=school_test" \
  -F "db_username=root" \
  -F "db_password=secret" \
  -F "file=@test_face.jpg"
```

---

## API compatibility

All endpoint paths, HTTP methods, form-field names, and response
shapes are **unchanged**.  The mobile client requires no modification
other than triggering re-registration of faces.

| Endpoint | Change |
|---|---|
| `GET /` | Response message now mentions InsightFace |
| `POST /register_face` | **Identical** contract |
| `POST /mark_attendance` | **Identical** contract |

---

## Rollback plan

If you need to revert to the old `face_recognition` engine:

```bash
git checkout main.py requirements.txt   # restore old files
pip install -r requirements.txt         # reinstall old dependencies
```

The old 128-d embeddings are **gone** (cleared in step 3) and would
need to be re-created from backed-up data or re-registration anyway.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: No module named 'insightface'` | Package not installed | `pip install insightface` |
| Model download hangs | Firewall / proxy blocking download | Set `HTTP_PROXY` / `HTTPS_PROXY` env vars, or manually download models to `.insightface_models/` |
| `Could not generate face embedding` | Image quality too low | Use higher-resolution images, ensure face is well-lit and front-facing |
| High false-accept rate | Threshold too low | Increase `SIMILARITY_THRESHOLD` in `config.py` (e.g. 0.40) |
| High false-reject rate | Threshold too high | Decrease `SIMILARITY_THRESHOLD` in `config.py` (e.g. 0.28) |
| Slow on CPU | Image too large | Lower `MAX_IMAGE_WIDTH` in `config.py` (e.g. 640) |
