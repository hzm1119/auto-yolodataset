# FastAPI Video to YOLO Dataset

This project uploads a video, extracts representative frames, removes near-duplicate frames, labels frames with DINO-X, and exports a YOLO-format dataset.

## Features

- FastAPI backend
- Browser upload page
- Video frame extraction with duplicate-frame filtering
- DINO-X detection
- Real-time annotation preview
- YOLO dataset export under `dataset/{job_id}/`

## Install

```powershell
pip install -r requirements.txt
```

## Run

Set your DINO-X token as an environment variable:

```powershell
$env:DINOX_TOKEN="your-token"
python -m uvicorn main:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

## Prompt Format

Use English class names separated by commas:

```text
person, eye, hand, phone
```

The generated dataset includes:

```text
dataset/{job_id}/
  images/train/
  images/val/
  labels/train/
  labels/val/
  classes.txt
  data.yaml
```

Generated datasets and videos are ignored by Git by default.
