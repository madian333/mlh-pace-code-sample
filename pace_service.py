import os
from tracking import load_yolo_model, run_tracker_logic
from physics import SpeedEngine
from utils import render_debug_video

class PaceService:
    def __init__(self, model_path='models/football_yolo_v11.pt'):
        self.model_path = model_path
        self.model = None

    def load_resources(self):
        if self.model is None:
            self.model = load_yolo_model(self.model_path)

    def process_content(self, video_path, user_height_cm, output_path, progress_callback=None):
        self.load_resources()

                                                                 
                                                     
        TRACK_FRAC  = 0.60
        RENDER_FRAC = 0.40

        def _tracking_cb(frac, msg):
            if progress_callback:
                progress_callback(frac * TRACK_FRAC, msg)

        def _render_cb(frac, msg):
            if progress_callback:
                progress_callback(TRACK_FRAC + frac * RENDER_FRAC, msg)

        tracks, fps, w, h, hip_data, total_frames = run_tracker_logic(
            video_path, self.model,
            progress_callback=_tracking_cb if progress_callback else None
        )

        if 1 not in tracks:
            return None

        physics_engine = SpeedEngine(fps, user_height_cm)
        hero_points = tracks[1]

                                                                         
        track_coverage = len(hero_points) / total_frames if total_frames > 0 else 0

        speeds, accels, speeds_ms, metrics = physics_engine.calculate_metrics(hero_points, hip_data)
        metrics['track_coverage'] = track_coverage

        final_video_path = render_debug_video(
            video_path, tracks, w, h, fps,
            speeds=speeds, accels=accels, output_path=output_path,
            hip_data=hip_data,
            progress_callback=_render_cb if progress_callback else None
        )
        
        return {
            "vid": final_video_path,
            "tracks": tracks,
            "speeds": speeds,
            "speeds_ms": speeds_ms,
            "accels": accels,
            "stats": metrics
        }