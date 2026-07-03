from __future__ import annotations

import os
import random
import shutil
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any

import cv2
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from utils.annotation import (
    DetectionConfig,
    convert_result_to_yolo_lines,
    create_dinox_client,
    detect_image_with_dinox,
    format_dino_prompt,
    parse_prompt_labels,
    write_dataset_manifest,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
DATASET_DIR = BASE_DIR / "dataset"

for directory in (STATIC_DIR, DATASET_DIR):
    directory.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="FastAPI Video Auto Labeler")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/dataset", StaticFiles(directory=DATASET_DIR), name="dataset")


@dataclass
class Preview:
    image_url: str
    width: int
    height: int
    detections: list[dict[str, Any]]


@dataclass
class Job:
    id: str
    filename: str
    video_path: str
    prompt: str
    fps: float
    train_ratio: float
    bbox_threshold: float
    iou_threshold: float
    duplicate_threshold: int
    token: str | None = field(repr=False, default=None)

    status: str = "queued"
    stage: str = "waiting"
    progress: int = 0
    frame_count: int = 0
    kept_frames: int = 0
    skipped_duplicates: int = 0
    processed_frames: int = 0
    detections: int = 0
    classes: list[str] = field(default_factory=list)
    previews: list[Preview] = field(default_factory=list)
    dataset_path: str | None = None
    error: str | None = None

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "prompt": self.prompt,
            "fps": self.fps,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "frame_count": self.frame_count,
            "kept_frames": self.kept_frames,
            "skipped_duplicates": self.skipped_duplicates,
            "processed_frames": self.processed_frames,
            "detections": self.detections,
            "classes": self.classes,
            "dataset_path": self.dataset_path,
            "error": self.error,
        }


jobs: dict[str, Job] = {}
jobs_lock = Lock()
executor = ThreadPoolExecutor(max_workers=int(os.getenv("JOB_WORKERS", "2")))


def update_job(job_id: str, **changes: Any) -> None:
    with jobs_lock:
        job = jobs[job_id]
        for key, value in changes.items():
            setattr(job, key, value)


def append_preview(job_id: str, preview: Preview, limit: int = 24) -> None:
    with jobs_lock:
        job = jobs[job_id]
        job.previews.append(preview)
        job.previews = job.previews[-limit:]


def save_upload(file: UploadFile) -> Path:
    suffix = Path(file.filename or "").suffix or ".mp4"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        return Path(tmp.name)


def average_hash(frame: Any, hash_size: int = 8) -> list[int]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
    mean_value = float(small.mean())
    return [1 if value > mean_value else 0 for value in small.flatten()]


def hamming_distance(left: list[int], right: list[int]) -> int:
    return sum(1 for a, b in zip(left, right) if a != b)


def extract_unique_frames(
    video_path: Path,
    output_dir: Path,
    target_fps: float,
    duplicate_threshold: int,
) -> tuple[list[Path], int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError("Video cannot be opened.")

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(int(round(source_fps / max(target_fps, 0.01))), 1)

    frame_index = 0
    saved_index = 0
    sampled_count = 0
    skipped_duplicates = 0
    kept_paths: list[Path] = []
    last_hash: list[int] | None = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if frame_index % step == 0:
            sampled_count += 1
            frame_hash = average_hash(frame)
            is_duplicate = (
                last_hash is not None
                and hamming_distance(frame_hash, last_hash) <= duplicate_threshold
            )
            if is_duplicate:
                skipped_duplicates += 1
            else:
                path = output_dir / f"frame_{saved_index:05d}.jpg"
                cv2.imwrite(str(path), frame)
                kept_paths.append(path)
                last_hash = frame_hash
                saved_index += 1

        frame_index += 1

    cap.release()

    if not kept_paths:
        raise RuntimeError("No usable frames were extracted.")

    return kept_paths, sampled_count, skipped_duplicates


def prepare_dataset_dirs(root: Path) -> dict[str, Path]:
    if root.exists():
        shutil.rmtree(root)

    dirs = {
        "images_train": root / "images" / "train",
        "images_val": root / "images" / "val",
        "labels_train": root / "labels" / "train",
        "labels_val": root / "labels" / "val",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def process_job(job_id: str) -> None:
    with jobs_lock:
        job = jobs[job_id]

    try:
        update_job(job_id, status="processing", stage="extracting frames", progress=5)

        dataset_root = DATASET_DIR / job.id
        dataset_dirs = prepare_dataset_dirs(dataset_root)
        with tempfile.TemporaryDirectory(prefix=f"video2dataset_{job.id}_") as temp_dir:
            frame_dir = Path(temp_dir) / "frames"
            frames, sampled_count, skipped_duplicates = extract_unique_frames(
                Path(job.video_path),
                frame_dir,
                job.fps,
                job.duplicate_threshold,
            )
            random.Random(job.id).shuffle(frames)
            update_job(
                job_id,
                frame_count=sampled_count,
                kept_frames=len(frames),
                skipped_duplicates=skipped_duplicates,
                stage="initializing DINO",
                progress=15,
            )

            config = DetectionConfig(
                prompt=format_dino_prompt(job.prompt),
                bbox_threshold=job.bbox_threshold,
                iou_threshold=job.iou_threshold,
            )
            client = create_dinox_client(job.token or os.getenv("DINOX_TOKEN"))
            class_to_id: dict[str, int] = {
                label: index for index, label in enumerate(parse_prompt_labels(job.prompt))
            }
            split_index = max(1, min(len(frames), int(len(frames) * job.train_ratio)))
            train_set = set(frames[:split_index])
            total_detections = 0

            for index, image_path in enumerate(frames, start=1):
                result = detect_image_with_dinox(client, image_path, config)
                lines, class_to_id, count, preview_detections = convert_result_to_yolo_lines(
                    result,
                    image_path,
                    class_to_id,
                    fallback_label=job.prompt,
                )
                total_detections += count

                subset = "train" if image_path in train_set else "val"
                dataset_image_path = dataset_dirs[f"images_{subset}"] / image_path.name
                shutil.copy2(image_path, dataset_image_path)
                (dataset_dirs[f"labels_{subset}"] / f"{image_path.stem}.txt").write_text(
                    "\n".join(lines) + ("\n" if lines else ""),
                    encoding="utf-8",
                )

                image = cv2.imread(str(image_path))
                height, width = image.shape[:2] if image is not None else (0, 0)
                append_preview(
                    job_id,
                    Preview(
                        image_url=f"/dataset/{job.id}/images/{subset}/{image_path.name}",
                        width=width,
                        height=height,
                        detections=preview_detections,
                    ),
                )

                update_job(
                    job_id,
                    stage=f"labeling {index}/{len(frames)}",
                    progress=15 + int(index / len(frames) * 80),
                    processed_frames=index,
                    detections=total_detections,
                    classes=[name for name, _ in sorted(class_to_id.items(), key=lambda item: item[1])],
                )

            class_names = [name for name, _ in sorted(class_to_id.items(), key=lambda item: item[1])]
            if not class_names:
                class_names = parse_prompt_labels(job.prompt)

            write_dataset_manifest(dataset_root, class_names)
        update_job(
            job_id,
            status="done",
            stage="done",
            progress=100,
            dataset_path=str(dataset_root),
            classes=class_names,
        )

    except Exception as exc:
        update_job(job_id, status="failed", stage="failed", progress=100, error=str(exc))
    finally:
        try:
            Path(job.video_path).unlink(missing_ok=True)
        except OSError:
            pass


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/jobs")
def list_jobs() -> dict[str, Any]:
    with jobs_lock:
        ordered = sorted(jobs.values(), key=lambda item: item.id, reverse=True)
        return {"jobs": [job.public() for job in ordered]}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found.")
        return {"job": jobs[job_id].public()}


@app.get("/api/jobs/{job_id}/annotations")
def get_annotations(job_id: str) -> dict[str, Any]:
    with jobs_lock:
        if job_id not in jobs:
            raise HTTPException(status_code=404, detail="Job not found.")
        job = jobs[job_id]
        return {
            "job": job.public(),
            "frames": [
                {
                    "image_url": preview.image_url,
                    "width": preview.width,
                    "height": preview.height,
                    "detections": preview.detections,
                }
                for preview in job.previews
            ],
        }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile = File(...),
    fps: float = Form(1.0),
    prompt: str = Form("object"),
    train_ratio: float = Form(0.8),
    bbox_threshold: float = Form(0.25),
    iou_threshold: float = Form(0.8),
    duplicate_threshold: int = Form(6),
    dinox_token: str | None = Form(None),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Please upload a video file.")
    if fps <= 0:
        raise HTTPException(status_code=400, detail="fps must be greater than 0.")
    if not 0 < train_ratio < 1:
        raise HTTPException(status_code=400, detail="train_ratio must be between 0 and 1.")
    if not 0 <= duplicate_threshold <= 64:
        raise HTTPException(status_code=400, detail="duplicate_threshold must be between 0 and 64.")

    job_id = uuid.uuid4().hex[:12]
    video_path = save_upload(file)
    job = Job(
        id=job_id,
        filename=file.filename,
        video_path=str(video_path),
        prompt=prompt.strip() or "object",
        fps=fps,
        train_ratio=train_ratio,
        bbox_threshold=bbox_threshold,
        iou_threshold=iou_threshold,
        duplicate_threshold=duplicate_threshold,
        token=dinox_token.strip() if dinox_token else None,
    )

    with jobs_lock:
        jobs[job_id] = job

    executor.submit(process_job, job_id)
    return {"job": job.public()}
