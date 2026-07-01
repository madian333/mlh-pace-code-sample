import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO
import mediapipe as mp
import os
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def cleanup_vram():
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

class CommonUtils:
    def __init__(self, app_mode="physical", custom_model_path=None):
        current_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_dir)
        models_dir = os.path.join(project_root, "models")

        if custom_model_path:
            self.model_path = custom_model_path
        elif app_mode == "pace":
            self.model_path = os.path.join(models_dir, "football_yolo_tuned.pt")
        elif app_mode == "dribbling":
            self.model_path = os.path.join(models_dir, "yolo26_ball_v1.pt")
        elif app_mode == "pass":
            self.model_path = os.path.join(models_dir, "pass_model.pt")
        else:
            self.model_path = os.path.join(models_dir, "base_yolo_seg.pt")

        if not os.path.exists(self.model_path):
            print(f"WARNING: Model file not found at: {self.model_path}")

                                             
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        
        self.pose_video = self.mp_pose.Pose(
            static_image_mode=False, 
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    @st.cache_resource
    def load_yolo_model(_self, model_path):
        model = YOLO(model_path)
        model.to(DEVICE)
        if DEVICE == "cuda":
            print(f"[GPU] YOLO model loaded on {torch.cuda.get_device_name(0)}")
        else:
            print("[CPU] CUDA not available - YOLO running on CPU")
        return model

    def get_yolo(self):
        return self.load_yolo_model(self.model_path)

    def get_pose_landmarks(self, frame, static_mode=False):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if static_mode:
            with self.mp_pose.Pose(static_image_mode=True, model_complexity=1) as pose:
                results = pose.process(frame_rgb)
        else:
            results = self.pose_video.process(frame_rgb)
        return (results.pose_landmarks.landmark, results.pose_landmarks) if results.pose_landmarks else (None, None)

    def draw_skeleton(self, frame, landmarks_obj):
        if landmarks_obj:
            self.mp_draw.draw_landmarks(frame, landmarks_obj, self.mp_pose.POSE_CONNECTIONS)

    def create_video_writer(self, output_path, fps, w, h):
        try:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        except:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        return out

    def get_video_thumbnail(self, video_path):
        cap = cv2.VideoCapture(video_path)
        ret, frame = cap.read()
        cap.release()
        if ret:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return None

    def check_and_fix_orientation(self, cap):
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return None, width, height

    def draw_modern_hud(self, frame, total, start_text, end_text, phase, phase_color, glow=False,
                         start_label="FREQ", end_label="INFO"):
        h, w, _ = frame.shape
        overlay = frame.copy()
        scale = max(0.6, min(h / 720.0, 1.5))
        
        c_bg = (20, 20, 25)
        c_accent = phase_color
        
        card_w, card_h = int(260 * scale), int(160 * scale)
        margin, corner = int(25 * scale), int(12 * scale)

        if glow:
            glow_overlay = frame.copy()
            glow_pad = int(8 * scale)
            gx1 = margin - glow_pad
            gy1 = margin - glow_pad
            gx2 = margin + card_w + glow_pad
            gy2 = margin + card_h + glow_pad
            cv2.rectangle(glow_overlay, (gx1, gy1), (gx2, gy2), phase_color, -1)
            cv2.addWeighted(glow_overlay, 0.25, frame, 0.75, 0, frame)
            overlay = frame.copy()
        
        cv2.rectangle(overlay, (margin+corner, margin), (margin+card_w-corner, margin+card_h), c_bg, -1)
        cv2.rectangle(overlay, (margin, margin+corner), (margin+card_w, margin+card_h-corner), c_bg, -1)
        
        for cx, cy in [(margin+corner, margin+corner), (margin+card_w-corner, margin+corner),
                       (margin+corner, margin+card_h-corner), (margin+card_w-corner, margin+card_h-corner)]:
            cv2.circle(overlay, (cx, cy), corner, c_bg, -1)
            
        header_h = int(38 * scale)
        cv2.rectangle(overlay, (margin+corner, margin), (margin+card_w-corner, margin+header_h), c_accent, -1)
        cv2.rectangle(overlay, (margin, margin+corner), (margin+card_w, margin+header_h), c_accent, -1)
        cv2.circle(overlay, (margin+corner, margin+corner), corner, c_accent, -1)
        cv2.circle(overlay, (margin+card_w-corner, margin+corner), corner, c_accent, -1)
        
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        
        font, font_b = cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX
        
        p_size = 0.6 * scale
        tx = margin + (card_w - cv2.getTextSize(phase, font, p_size, 1)[0][0]) // 2
        cv2.putText(frame, phase, (tx, margin + int(26*scale)), font, p_size, (255,255,255), 1, cv2.LINE_AA)
        
        cv2.putText(frame, str(total), (margin+int(25*scale), margin+int(95*scale)), font_b, 2.2*scale, (255,255,255), 3, cv2.LINE_AA)
        cv2.putText(frame, "REPS", (margin+int(25*scale), margin+int(120*scale)), font, 0.5*scale, (160,160,160), 1, cv2.LINE_AA)
        
        sx = margin + int(145*scale)
        cv2.putText(frame, start_label, (sx, margin+int(65*scale)), font, 0.4*scale, (255,200,50), 1, cv2.LINE_AA)
        cv2.putText(frame, str(start_text), (sx, margin+int(90*scale)), font_b, 0.8*scale, (255,255,255), 1, cv2.LINE_AA)
        
        cv2.putText(frame, end_label, (sx, margin+int(115*scale)), font, 0.4*scale, (80,80,255), 1, cv2.LINE_AA)
        cv2.putText(frame, str(end_text), (sx, margin+int(140*scale)), font_b, 0.8*scale, (255,255,255), 1, cv2.LINE_AA)
        
        return frame

    def render_debug_video(self, video_path, tracks, w, h, fps, speeds, accels, output_path):
        cap = cv2.VideoCapture(video_path)
        try:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
        except:
            fourcc = cv2.VideoWriter_fourcc(*'avc1')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        hero_track = tracks.get(1, [])

        hero_lookup = {}
        for i, data in enumerate(hero_track):
            frame_idx = data[0]
            box = data[1:] 
            hero_lookup[frame_idx] = (i, box)

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if frame_idx in hero_lookup:
                idx, (x, y, bw, bh) = hero_lookup[frame_idx]
                
                p1 = (int(x), int(y))
                p2 = (int(x + bw), int(y + bh))
                cv2.rectangle(frame, p1, p2, (0, 255, 127), 2)
                
                s_val = speeds[idx] if idx < len(speeds) else 0.0
                a_val = accels[idx] if idx < len(accels) else 0.0
                
                label_s = f"{s_val:.1f} km/h"
                label_a = f"{a_val:.1f} m/s2"
                
                cv2.putText(frame, label_s, (int(x), int(y)-25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 127), 2)
                cv2.putText(frame, label_a, (int(x), int(y)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50, 200, 255), 2)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()
        return output_path


def render_debug_video(video_path, tracks, w, h, fps, speeds, accels, output_path, hip_data=None, progress_callback=None):
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose(
        static_image_mode=True,
        model_complexity=0,
        min_detection_confidence=0.3,
    )

    cap = cv2.VideoCapture(video_path)
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    try:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))
    except:
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    hero_track = tracks.get(1, [])

    hero_lookup = {}
    for i, data in enumerate(hero_track):
        frame_idx = data[0]
        box = data[1:]
        hero_lookup[frame_idx] = (i, box)

                                                              
    trail_points = []                                                        
    for i, data in enumerate(hero_track):
        fidx = int(data[0])
        if hip_data and fidx in hip_data:
            tx, ty = hip_data[fidx]
        else:
            tx = data[1] + data[3] / 2
            ty = data[2] + data[4]
        trail_points.append((fidx, int(tx), int(ty)))

                                                    
    scale = max(0.5, min(h / 720.0, 1.8))

                                                   
    COL_BOX      = (56, 239, 125)                   
    COL_BOX_GLOW = (20, 180, 80)                             
    COL_SPEED    = (56, 239, 125)             
    COL_MS       = (0, 230, 200)                 
    COL_ACCEL    = (50, 200, 255)                    
    COL_HIP      = (0, 100, 255)                          
    COL_TRAIL    = (0, 220, 255)                     
    COL_SKEL_J   = (0, 255, 200)                       
    COL_SKEL_L   = (200, 200, 0)                             
    COL_HUD_BG   = (20, 20, 25)                            
    COL_HUD_ACC  = (56, 239, 125)                 

    frame_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx in hero_lookup:
            idx, (x, y, bw, bh) = hero_lookup[frame_idx]
            ix, iy, ibw, ibh = int(x), int(y), int(bw), int(bh)
            fh, fw = frame.shape[:2]

                                                    
                                                                                
                                                                                
            TRAIL_LEN = int(fps * 1.5)                         
            trail_now = [(tx, ty) for (tf, tx, ty) in trail_points
                         if frame_idx - TRAIL_LEN <= tf <= frame_idx]
            if len(trail_now) >= 2:
                overlay_trail = frame.copy()
                for k in range(1, len(trail_now)):
                                                                  
                    alpha_k = k / len(trail_now)
                    thickness = max(1, int(2 * scale * alpha_k + 1))
                                                                   
                    b_val = int(255 * (1 - alpha_k))
                    g_val = int(220 * alpha_k)
                    r_val = int(255 * alpha_k)
                    cv2.line(overlay_trail, trail_now[k - 1], trail_now[k],
                             (b_val, g_val, r_val), thickness, cv2.LINE_AA)
                cv2.addWeighted(overlay_trail, 0.7, frame, 0.3, 0, frame)

                                        
            pad_x = int(ibw * 0.2)
            pad_y = int(ibh * 0.2)
            cx1 = max(0, ix - pad_x)
            cy1 = max(0, iy - pad_y)
            cx2 = min(fw, ix + ibw + pad_x)
            cy2 = min(fh, iy + ibh + pad_y)

            if (cx2 - cx1) >= 20 and (cy2 - cy1) >= 20:
                crop = frame[cy1:cy2, cx1:cx2]
                res = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                if res.pose_landmarks:
                    mp_draw.draw_landmarks(
                        crop, res.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        mp_draw.DrawingSpec(color=COL_SKEL_J, thickness=2, circle_radius=int(3 * scale)),
                        mp_draw.DrawingSpec(color=COL_SKEL_L, thickness=int(2 * scale)),
                    )

                                                
            if hip_data and frame_idx in hip_data:
                hx = int(hip_data[frame_idx][0])
                hy = int(hip_data[frame_idx][1])
                            
                cv2.circle(frame, (hx, hy), int(12 * scale), COL_HIP, int(2 * scale), cv2.LINE_AA)
                            
                cv2.circle(frame, (hx, hy), int(6 * scale), COL_HIP, -1, cv2.LINE_AA)
                                  
                cv2.circle(frame, (hx, hy), int(2 * scale), (255, 255, 255), -1, cv2.LINE_AA)

                                                                     
            p1, p2 = (ix, iy), (ix + ibw, iy + ibh)
                                                          
            overlay_box = frame.copy()
            cv2.rectangle(overlay_box, (ix - 1, iy - 1), (ix + ibw + 1, iy + ibh + 1),
                          COL_BOX_GLOW, max(3, int(4 * scale)), cv2.LINE_AA)
            cv2.addWeighted(overlay_box, 0.4, frame, 0.6, 0, frame)
                      
            cv2.rectangle(frame, p1, p2, COL_BOX, max(1, int(2 * scale)), cv2.LINE_AA)

                                                                            
            corner_len = max(8, int(20 * scale))
            corner_t = max(2, int(3 * scale))
            corners = [
                (p1, (p1[0] + corner_len, p1[1]), (p1[0], p1[1] + corner_len)),
                ((p2[0], p1[1]), (p2[0] - corner_len, p1[1]), (p2[0], p1[1] + corner_len)),
                ((p1[0], p2[1]), (p1[0] + corner_len, p2[1]), (p1[0], p2[1] - corner_len)),
                (p2, (p2[0] - corner_len, p2[1]), (p2[0], p2[1] - corner_len)),
            ]
            for corner, h_end, v_end in corners:
                cv2.line(frame, corner, h_end, (255, 255, 255), corner_t, cv2.LINE_AA)
                cv2.line(frame, corner, v_end, (255, 255, 255), corner_t, cv2.LINE_AA)

                                                                            
            s_val = speeds[idx] if idx < len(speeds) else 0.0
            s_ms = s_val / 3.6
            a_val = accels[idx] if idx < len(accels) else 0.0

            _draw_pill_label(frame, f"{s_val:.1f} km/h", ix, iy - int(58 * scale),
                             COL_SPEED, scale)
            _draw_pill_label(frame, f"{s_ms:.1f} m/s", ix, iy - int(34 * scale),
                             COL_MS, scale)
            _draw_pill_label(frame, f"{a_val:.1f} m/s\u00b2", ix, iy - int(10 * scale),
                             COL_ACCEL, scale)

                                                                     
        if frame_idx in hero_lookup:
            _draw_hud_panel(frame, s_val, s_ms, a_val, w, scale,
                            COL_HUD_BG, COL_HUD_ACC)

        out.write(frame)
        if progress_callback:
            frac = min(frame_idx / total_frames, 1.0)
            frames_left = max(total_frames - frame_idx - 1, 0)
            progress_callback(frac, f"Rendering ΓÇö frame {frame_idx + 1} / {total_frames}  ({frames_left} frames left)")
        frame_idx += 1

    cap.release()
    out.release()
    pose.close()
    return output_path


def _draw_pill_label(frame, text, x, y, color, scale):
    """Draw a text label with a semi-transparent rounded-rect background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5 * scale
    thickness = max(1, int(1.5 * scale))
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

    pad_x, pad_y = int(8 * scale), int(4 * scale)
    rx1 = x - pad_x
    ry1 = y - th - pad_y
    rx2 = x + tw + pad_x
    ry2 = y + pad_y

                                      
    overlay = frame.copy()
    cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (15, 15, 20), -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

                        
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), color, 1, cv2.LINE_AA)

          
    cv2.putText(frame, text, (x, y), font, font_scale, color, thickness, cv2.LINE_AA)


def _draw_hud_panel(frame, speed_kmh, speed_ms, accel, frame_w, scale, bg_col, accent_col):
    """Draw a compact live-stats HUD in the top-right corner."""
    fh, fw = frame.shape[:2]
    panel_w = int(180 * scale)
    panel_h = int(90 * scale)
    margin = int(15 * scale)

    px1 = fw - panel_w - margin
    py1 = margin
    px2 = fw - margin
    py2 = margin + panel_h

                      
    overlay = frame.copy()
    cv2.rectangle(overlay, (px1, py1), (px2, py2), bg_col, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

                    
    cv2.rectangle(frame, (px1, py1), (px2, py1 + int(3 * scale)), accent_col, -1)

           
    font = cv2.FONT_HERSHEY_SIMPLEX
    fs_title = 0.35 * scale
    fs_val = 0.55 * scale
    thick = max(1, int(1.5 * scale))

    cv2.putText(frame, "LIVE SPEED", (px1 + int(8 * scale), py1 + int(18 * scale)),
                font, fs_title, (160, 160, 160), 1, cv2.LINE_AA)

                         
    speed_text = f"{speed_kmh:.1f}"
    cv2.putText(frame, speed_text, (px1 + int(8 * scale), py1 + int(50 * scale)),
                font, fs_val * 1.4, accent_col, thick, cv2.LINE_AA)
          
    (stw, _), _ = cv2.getTextSize(speed_text, font, fs_val * 1.4, thick)
    cv2.putText(frame, "km/h", (px1 + int(8 * scale) + stw + int(4 * scale), py1 + int(50 * scale)),
                font, fs_title, (160, 160, 160), 1, cv2.LINE_AA)

                                 
    sec_text = f"{speed_ms:.1f} m/s  |  {accel:.1f} m/s\u00b2"
    cv2.putText(frame, sec_text, (px1 + int(8 * scale), py1 + int(72 * scale)),
                font, fs_title, (180, 180, 180), 1, cv2.LINE_AA)
