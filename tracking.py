import cv2
import numpy as np
import os
import torch
from ultralytics import YOLO
import mediapipe as mp

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_yolo_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    model = YOLO(model_path)
    model.to(DEVICE)
    if DEVICE == "cuda":
        print(f"[GPU] Tracking model loaded on {torch.cuda.get_device_name(0)}")
    else:
        print("[CPU] CUDA not available - tracking on CPU")
    return model

def calculate_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA + 1) * max(0, yB - yA + 1)
    boxAArea = (boxA[2] - boxA[0] + 1) * (boxA[3] - boxA[1] + 1)
    boxBArea = (boxB[2] - boxB[0] + 1) * (boxB[3] - boxB[1] + 1)
    float_div = float(boxAArea + boxBArea - interArea)
    if float_div == 0: return 0.0
    return interArea / float_div

def get_box_center(box):
    return np.array([box[0] + box[2]/2, box[1] + box[3]/2])


def _optical_flow_track(prev_frame, curr_frame, bbox, pad_factor=0.3):
    """Track a bbox between two consecutive frames using Lucas-Kanade sparse
    optical flow.  Detects feature points (Shi-Tomasi corners) inside the
    hero's bbox, tracks them into the next frame, and uses the median
    displacement as the bbox shift.

    Works even when the object is unrecognisable (motion blur, low contrast)
    because it tracks raw pixel patterns, not semantic features.
    """
    x, y, w, h = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    fh, fw = prev_frame.shape[:2]

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

                                               
    mx = int(w * pad_factor)
    my = int(h * pad_factor)
    rx1 = max(0, int(x) - mx)
    ry1 = max(0, int(y) - my)
    rx2 = min(fw, int(x + w) + mx)
    ry2 = min(fh, int(y + h) + my)

    mask = np.zeros((fh, fw), dtype=np.uint8)
    mask[ry1:ry2, rx1:rx2] = 255

    features = cv2.goodFeaturesToTrack(
        prev_gray, mask=mask, maxCorners=100,
        qualityLevel=0.01, minDistance=5, blockSize=7,
    )
    if features is None or len(features) < 3:
        return None

                                                             
    next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, features, None,
        winSize=(21, 21), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    good = status.ravel() == 1
    if good.sum() < 3:
        return None

    displ = next_pts[good] - features[good]             
    dx = float(np.median(displ[:, 0, 0]))
    dy = float(np.median(displ[:, 0, 1]))

    return (x + dx, y + dy, w, h)


def _extract_hip_position(frame, bbox, pose, return_confidence=False):
    """
    Run MediaPipe inside a padded bbox crop and return the hip midpoint
    in absolute frame coordinates, or None if detection fails.
    When return_confidence=True, returns (hip_xy, confidence) tuple.
    """
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    fh, fw = frame.shape[:2]
    pad_x, pad_y = int(w * 0.2), int(h * 0.2)
    x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
    x2, y2 = min(fw, x + w + pad_x), min(fh, y + h + pad_y)
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return (None, 0.0) if return_confidence else None

    crop = frame[y1:y2, x1:x2]
    results = pose.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    if not results.pose_landmarks:
        return (None, 0.0) if return_confidence else None

    lm = results.pose_landmarks.landmark
    lh, rh = lm[23], lm[24]                       

    vis = 0.3
    conf = 0.0
    if lh.visibility >= vis and rh.visibility >= vis:
        nx, ny = (lh.x + rh.x) / 2, (lh.y + rh.y) / 2
        conf = float((lh.visibility + rh.visibility) / 2.0)
    elif lh.visibility >= vis:
        nx, ny = lh.x, lh.y
        conf = float(lh.visibility)
    elif rh.visibility >= vis:
        nx, ny = rh.x, rh.y
        conf = float(rh.visibility)
    else:
        return (None, 0.0) if return_confidence else None

    hip = (x1 + nx * (x2 - x1), y1 + ny * (y2 - y1))
    if return_confidence:
        return hip, conf
    return hip


def keep_only_hero_track(raw_tracks, width, height, fps=30.0):
    if not raw_tracks: return {}

    best_tid = -1
    max_score = 0
    track_stats = {} 

    for tid, points in raw_tracks.items():
        if not points: continue
        points.sort(key=lambda x: x[0])
        avg_area = np.mean([p[3]*p[4] for p in points])
        score = len(points) * avg_area
        
        if score > max_score:
            max_score = score
            best_tid = tid
            
        track_stats[tid] = {
            'start': points[0][0],
            'end': points[-1][0],
            'last_pos': get_box_center(points[-1][1:]),
            'first_pos': get_box_center(points[0][1:]),
            'data': points
        }

    if best_tid == -1: return {}

    hero_frames = {p[0]: list(p[1:]) for p in track_stats[best_tid]['data']}
    sorted_tids = sorted(track_stats.keys(), key=lambda k: track_stats[k]['start'])

                                                         
    gap_threshold = int(round(fps * 2.0))
    
    for _ in range(5):
        current_end = max(hero_frames.keys())
        last_center = get_box_center(hero_frames[current_end])

        for tid in sorted_tids:
            if tid == best_tid or not track_stats[tid]['data']: continue
            stats = track_stats[tid]
            
            should_merge = False
            if 0 < (stats['start'] - current_end) < gap_threshold:
                if np.linalg.norm(stats['first_pos'] - last_center) < (width * 0.25):
                    should_merge = True

            if stats['start'] in hero_frames:
                hb = hero_frames[stats['start']]
                hb_fmt = [hb[0], hb[1], hb[0]+hb[2], hb[1]+hb[3]]
                sb = stats['data'][0]
                sb_fmt = [sb[1], sb[2], sb[1]+sb[3], sb[2]+sb[4]]
                if calculate_iou(hb_fmt, sb_fmt) > 0.3:
                    should_merge = True

            if should_merge:
                for p in stats['data']:
                    f, x, y, w, h = p
                    if f not in hero_frames or (w*h > hero_frames[f][2]*hero_frames[f][3]):
                        hero_frames[f] = [x, y, w, h]
                track_stats[tid]['data'] = [] 

    final = {1: [(f, *hero_frames[f]) for f in sorted(hero_frames.keys())]}
    return final


def _trim_at_frame_exit(hero_points, width, height, margin_frac=0.02):
    """Trim the hero track the moment the bbox leaves the visible frame.

    When a player sprints out of frame the YOLO bbox (and optical-flow
    continuation) clings to the edge, producing near-zero displacement
    for many frames.  This inflates run duration and suppresses avg speed.

    Strategy: find the longest *interior* run of frames where the bbox
    is fully inside the safe zone.  This naturally handles both entering
    and exiting without the forward/backward passes conflicting.
    """
    if len(hero_points) < 2:
        return hero_points

    mx = max(3, int(width * margin_frac))
    my = max(3, int(height * margin_frac))

    inside = []
    for i, p in enumerate(hero_points):
        bx, by, bw, bh = float(p[1]), float(p[2]), float(p[3]), float(p[4])
        ok = bx >= mx and by >= my and (bx + bw) <= (width - mx) and (by + bh) <= (height - my)
        inside.append(ok)

                                                    
    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for i, ok in enumerate(inside):
        if ok:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
        else:
            cur_len = 0

    if best_len < 2:
        return hero_points

    trimmed = hero_points[best_start:best_start + best_len]
    return trimmed


def _reconstruct_track_from_hips(video_path, hero_points, hip_positions,
                                  fps, width, height):
    """Hip-first trajectory reconstruction.

    When YOLO produces garbage bboxes (e.g. giant detections spanning half
    the frame) but MediaPipe correctly finds the player's hips inside those
    boxes, the hip trajectory is the only reliable signal.

    This function:
    1. Takes the hip trajectory as ground truth.
    2. Builds properly-sized bboxes centred on each hip point.
    3. Backtracks from the first hip frame to frame 0 using optical flow,
       validating each step with MediaPipe (pose must be found).
    4. Forward-tracks from the last hip frame the same way.
    5. Returns a clean hero track + updated hip_positions covering the
       extended range.

    Only activates when the hip trajectory is reliable enough (--- 5 frames)
    and covers a meaningful portion of the existing hero track.
    """
    if len(hip_positions) < 5 or len(hero_points) < 2:
        return hero_points, hip_positions

                                                                         
                                                                          
    areas = [float(p[3]) * float(p[4]) for p in hero_points]
    median_area = float(np.median(areas))
    frame_area = width * height
    if median_area < frame_area * 0.15:
                                                        
        return hero_points, hip_positions

                                                               
                                                                        
                                                                  
    est_w, est_h = None, None

    pose_measure = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.3,
    )

    hip_frames_sorted = sorted(hip_positions.keys())
                                                                
    mid_idx = len(hip_frames_sorted) // 2
    measure_frame_idx = hip_frames_sorted[mid_idx]

    cap_m = cv2.VideoCapture(video_path)
    if cap_m.isOpened():
        cap_m.set(cv2.CAP_PROP_POS_FRAMES, measure_frame_idx)
        ret_m, frame_m = cap_m.read()
        if ret_m:
            hx_m, hy_m = hip_positions[measure_frame_idx]
                                                     
            search_w = int(width * 0.3)
            search_h = int(height * 0.8)
            sx1 = max(0, int(hx_m) - search_w // 2)
            sy1 = max(0, int(hy_m) - search_h // 2)
            sx2 = min(width, sx1 + search_w)
            sy2 = min(height, sy1 + search_h)

            crop = frame_m[sy1:sy2, sx1:sx2]
            res = pose_measure.process(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            if res.pose_landmarks:
                lm = res.pose_landmarks.landmark
                                                       
                xs = [l.x * (sx2 - sx1) for l in lm if l.visibility > 0.3]
                ys = [l.y * (sy2 - sy1) for l in lm if l.visibility > 0.3]
                if len(xs) >= 5:
                    body_w = max(xs) - min(xs)
                    body_h = max(ys) - min(ys)
                                                                       
                    est_w = body_w * 1.4
                    est_h = body_h * 1.3
        cap_m.release()
    pose_measure.close()

                                                         
    if est_w is None or est_w < 30 or est_h is None or est_h < 60:
        est_h = height * 0.35                                  
        est_w = est_h * 0.4                          

                                        
    hip_frames = sorted(hip_positions.keys())
    new_track = {}
    new_hips = dict(hip_positions)        

    for fidx in hip_frames:
        hx, hy = hip_positions[fidx]
                                                       
        bx = hx - est_w / 2
        by = hy - est_h * 0.6
        new_track[fidx] = (fidx, bx, by, est_w, est_h)

    first_hip = hip_frames[0]
    last_hip = hip_frames[-1]
    last_hero_frame = max(int(p[0]) for p in hero_points)
    total_frames = max(last_hero_frame, last_hip) + 1

                                                            
    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.3,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        pose.close()
        return hero_points, hip_positions

                                                                       
    all_frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames.append(frame)
    cap.release()

    num_frames = len(all_frames)
    if num_frames < 2:
        pose.close()
        return hero_points, hip_positions

                                       
    if first_hip > 0 and first_hip < num_frames:
        anchor = new_track[first_hip]
        bx, by_c, bw, bh = float(anchor[1]), float(anchor[2]), float(anchor[3]), float(anchor[4])

        for i in range(first_hip - 1, -1, -1):
            if i >= num_frames or i + 1 >= num_frames:
                break

            tracked = _optical_flow_track(all_frames[i + 1], all_frames[i],
                                           (bx, by_c, bw, bh))
            if tracked is None:
                break

            tx, ty, tw, th = tracked
                          
            if tx < -tw * 0.5 or ty < -th * 0.5 or tx > width or ty > height:
                break

                            
            tx = max(0.0, min(tx, width - tw))
            ty = max(0.0, min(ty, height - th))

                                     
            hip, hconf = _extract_hip_position(all_frames[i], tracked, pose,
                                                return_confidence=True)
            if hip is None:
                break                   

            new_track[i] = (i, tx, ty, tw, th)
            new_hips[i] = hip
            bx, by_c, bw, bh = tx, ty, tw, th

                                       
    if last_hip < num_frames - 1:
        anchor = new_track[last_hip]
        bx, by_c, bw, bh = float(anchor[1]), float(anchor[2]), float(anchor[3]), float(anchor[4])

        for i in range(last_hip + 1, num_frames):
            if i - 1 >= num_frames:
                break

            tracked = _optical_flow_track(all_frames[i - 1], all_frames[i],
                                           (bx, by_c, bw, bh))
            if tracked is None:
                break

            tx, ty, tw, th = tracked
            if tx < -tw * 0.5 or ty < -th * 0.5 or tx > width or ty > height:
                break

            tx = max(0.0, min(tx, width - tw))
            ty = max(0.0, min(ty, height - th))

            hip, hconf = _extract_hip_position(all_frames[i], tracked, pose,
                                                return_confidence=True)
            if hip is None:
                break

            new_track[i] = (i, tx, ty, tw, th)
            new_hips[i] = hip
            bx, by_c, bw, bh = tx, ty, tw, th

    pose.close()

                                                                            
    if len(new_track) < 5:
        return hero_points, hip_positions

                             
    reconstructed = [new_track[f] for f in sorted(new_track.keys())]
    return reconstructed, new_hips


def _interpolate_hero_gaps(hero_points, fps=30.0):
    """
    Fill gaps in the hero track via linear interpolation.

    The max gap is time-based (~1 second) so behaviour is identical
    regardless of frame rate.  For a player sprinting in a straight line,
    linear interpolation is accurate enough to preserve the average-speed
    calculation (total_distance / total_time).
    """
    max_gap = max(10, int(round(fps * 2.0)))             

    if len(hero_points) < 2:
        return hero_points

    by_frame = {p[0]: p for p in hero_points}
    frames_sorted = sorted(by_frame.keys())
    filled = [by_frame[frames_sorted[0]]]

    for k in range(1, len(frames_sorted)):
        prev_f = frames_sorted[k - 1]
        curr_f = frames_sorted[k]
        gap = curr_f - prev_f

        if 1 < gap <= max_gap:
            p0 = by_frame[prev_f]                       
            p1 = by_frame[curr_f]
            for g in range(1, gap):
                t = g / gap
                interp = (
                    prev_f + g,
                    p0[1] + (p1[1] - p0[1]) * t,
                    p0[2] + (p1[2] - p0[2]) * t,
                    p0[3] + (p1[3] - p0[3]) * t,
                    p0[4] + (p1[4] - p0[4]) * t,
                )
                filled.append(interp)

        filled.append(by_frame[curr_f])

    return filled


def _fill_gaps_and_extract_hips(video_path, hero_points, fps,
                                progress_callback=None):
    """Combined second pass: fill tracking gaps + extract hip positions.

    1. Uses Farneback dense optical flow to bridge frames where YOLO lost
       the player (motion blur, contrast issues in 4K). Optical flow
       tracks raw pixel displacement --- it doesn't need to recognise the
       object, just see that pixels are moving. Gap fills up to 3 s.
    2. Runs MediaPipe on every frame that has a valid bbox (original or
       flow-tracked) to extract the hip midpoint.

    A single sequential video read replaces two separate passes.
    """
    if len(hero_points) < 2:
        return hero_points, {}, {}

    by_frame = {int(p[0]): p for p in hero_points}
    first_frame = min(by_frame.keys())
    last_frame = max(by_frame.keys())
    max_gap = int(fps * 3.0)
    span = max(last_frame - first_frame, 1)

    pose = mp.solutions.pose.Pose(
        static_image_mode=True,
        model_complexity=1,
        min_detection_confidence=0.3,
    )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        pose.close()
        return hero_points, {}, {}

    new_points = {}
    hip_positions = {}
    hip_confidences = {}
    current_bbox = None
    prev_frame = None
    gap_count = 0

    if first_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)

    frame_idx = first_frame
    while frame_idx <= last_frame:
        ret, frame = cap.read()
        if not ret:
            break

        bbox = None

        if frame_idx in by_frame:
                                               
            p = by_frame[frame_idx]
            bbox = (float(p[1]), float(p[2]), float(p[3]), float(p[4]))
            current_bbox = bbox
            gap_count = 0

        elif (prev_frame is not None and current_bbox is not None
              and gap_count < max_gap):
                                                  
            tracked = _optical_flow_track(prev_frame, frame, current_bbox)
            if tracked is not None:
                bbox = tracked
                current_bbox = tracked
                new_points[frame_idx] = (frame_idx, *tracked)
                gap_count += 1

                                                
        if bbox is not None:
            hip, hconf = _extract_hip_position(frame, bbox, pose, return_confidence=True)
            if hip is not None:
                hip_positions[frame_idx] = hip
                hip_confidences[frame_idx] = hconf

        if progress_callback:
            progress_callback(min((frame_idx - first_frame) / span, 1.0))

        prev_frame = frame
        frame_idx += 1

    cap.release()
    pose.close()

                                                               
    existing = {int(p[0]) for p in hero_points}
    added = [new_points[f] for f in sorted(new_points.keys())
             if f not in existing]
    if added:
        combined = list(hero_points) + added
        combined.sort(key=lambda p: p[0])
        return combined, hip_positions, hip_confidences

    return hero_points, hip_positions, hip_confidences


def run_tracker_logic(video_path, model, progress_callback=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): return {}, 0, 0, 0, {}, 0

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)

                                                                    
                                            
    TRACK_FRAC = 0.65
    HIP_FRAC   = 0.35

    raw_tracks = {}
    yolo_conf = {}                                          
    frame_idx = 0

                                     
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break

        results = model.track(frame, persist=True, tracker="bytetrack.yaml",
                      conf=0.1, iou=0.5, verbose=False,
                      device=DEVICE)

        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xywh.cpu().numpy()
            ids   = results[0].boxes.id.cpu().numpy().astype(int)
            confs = results[0].boxes.conf.cpu().numpy()
            for box, tid, c in zip(boxes, ids, confs):
                x, y = int(box[0] - box[2] / 2), int(box[1] - box[3] / 2)
                if tid not in raw_tracks:
                    raw_tracks[tid] = []
                raw_tracks[tid].append((frame_idx, x, y, box[2], box[3]))
                yolo_conf[frame_idx] = float(c)

        if progress_callback:
            frac = min(frame_idx / total_frames, 1.0) * TRACK_FRAC
            frames_left = max(total_frames - frame_idx - 1, 0)
            progress_callback(frac, f"YOLO tracking --- frame {frame_idx + 1} / {total_frames}  ({frames_left} frames left)")

        frame_idx += 1
    cap.release()

    hero_tracks = keep_only_hero_track(raw_tracks, width, height, fps)

                                                      
    if 1 in hero_tracks:
        hero_tracks[1] = _trim_at_frame_exit(hero_tracks[1], width, height)

    if 1 in hero_tracks:
                                                                     
        def _hip_cb(frac):
            if progress_callback:
                frames_done = int(frac * total_frames)
                frames_left = max(total_frames - frames_done, 0)
                progress_callback(
                    TRACK_FRAC + frac * HIP_FRAC,
                    f"Gap-fill & hip detection --- frame {frames_done} / {total_frames}  ({frames_left} left)"
                )

        hero_tracks[1], hip_positions, hip_conf = _fill_gaps_and_extract_hips(
            video_path, hero_tracks[1], fps, progress_callback=_hip_cb
        )

                                                    
                                                                   
                                                           
        pre_reconstruct_len = len(hero_tracks[1])
        hero_tracks[1], hip_positions = _reconstruct_track_from_hips(
            video_path, hero_tracks[1], hip_positions, fps, width, height
        )
        reconstructed = len(hero_tracks[1]) != pre_reconstruct_len

                                                                           
        hero_tracks[1] = _trim_at_frame_exit(hero_tracks[1], width, height)

                                        
                                                                   
                                                                      
        if not reconstructed:
            for fidx in list(hip_positions.keys()):
                yc = yolo_conf.get(fidx, 1.0)
                hc = hip_conf.get(fidx, 0.0)
                if yc < 0.4 and hc <= 0.6:
                    if fidx in hip_positions:
                        del hip_positions[fidx]

                                                           
        hero_tracks[1] = _interpolate_hero_gaps(hero_tracks[1], fps)
    else:
        hip_positions = {}

    return hero_tracks, fps, width, height, hip_positions, total_frames
