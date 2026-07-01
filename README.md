# Pace Analysis Code Sample

This repository is an extracted, pace-focused code sample from a larger football AI project.

## What It Does

- Detects and tracks the main player in video clips.
- Estimates speed and acceleration metrics from tracked motion.
- Produces an annotated output video.
- Provides a Streamlit app for single-video and batch analysis workflows.

## Project Structure

- `app.py`: Streamlit UI for pace analysis.
- `pace_service.py`: Pipeline orchestration.
- `tracking.py`: Tracking and hero-track recovery logic.
- `physics.py`: Speed and acceleration metric engine.
- `utils.py`: Video rendering and helper utilities.
- `assets/style.css`: UI styling.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Add model weights to `models/football_yolo_tuned.pt`.
4. Run:

```bash
streamlit run app.py
```

## Notes

- This sample intentionally excludes training notebooks and unrelated modules.
- Source comments were removed for portfolio submission style consistency.
