import numpy as np
from scipy.signal import medfilt, savgol_filter


class SpeedEngine:
    """
    Estimate running speed from bounding-box tracks and a known player height.

    Key improvements over the naive per-frame approach
    --------------------------------------------------
    * **Standing-height reference** --- The pixel---metre scale is anchored on the
      player's *pre-run* (standing) bbox height, which avoids the scale drift
      caused by forward lean during sprinting.  Falls back to the 90th
      percentile of all heights when no standing phase is detected.

    * **Running-phase detection** --- A velocity threshold finds the first and
      last frames with *sustained* motion so idle periods at the start / end of
      the clip are excluded from every metric.

    * **Dominant-direction projection** --- Per-frame displacement is projected
      onto the overall direction of travel, removing gait-bobbing noise in the
      perpendicular axis and preventing inflated speed from vertical jitter.

    * **Outlier-spike clamping** --- Individual frames where the bbox teleports
      (tracker glitch) are clamped to the local median instead of producing a
      spike that propagates through the EMA.

    * **Distance-based average speed** --- The average speed is calculated as
      total_run_distance / run_duration rather than a frame-average, giving a
      much more stable estimate that matches real-world stopwatch measurements.
    """

    _SPEED_CEILING_MS = 12.5                                               
    _MOTION_THRESH_MS = 1.0                                         
    _ONSET_SECONDS    = 0.1                                                    

    def __init__(self, fps, user_height_cm):
        self.fps = float(fps)
        self.user_height_m = user_height_cm / 100.0
                                                                           
        self._onset_frames = max(2, int(round(self._ONSET_SECONDS * self.fps)))

                                                                        
                    
                                                                        

    def preprocess_tracks(self, track_points):
        """Median-filter x/y/w/h to suppress single-frame tracking jitter.

        The kernel size adapts to FPS so that it always covers roughly the
        same *time window* (~0.17 s) regardless of frame rate.  This keeps
        the smoothing consistent between 30 fps and 60 fps footage.
        """
        n = len(track_points)
        if n < 5:
            return track_points

        raw_x = np.array([p[1] for p in track_points])
        raw_y = np.array([p[2] for p in track_points])
        raw_w = np.array([p[3] for p in track_points])
        raw_h = np.array([p[4] for p in track_points])

                                                      
        k = max(5, int(round(0.17 * self.fps)))
        if k % 2 == 0:
            k += 1
        k = min(k, n if n % 2 else n - 1)

        fx, fy = medfilt(raw_x, k), medfilt(raw_y, k)
        fw, fh = medfilt(raw_w, k), medfilt(raw_h, k)

        return [(track_points[i][0], fx[i], fy[i], fw[i], fh[i])
                for i in range(n)]

                                                                        
                      
                                                                        

    def _compute_reference_scale(self, heights, standing_mask=None):
        """
        metres-per-pixel using the most reliable height reference.

        1. If a *standing* phase is available (--- 3 valid frames before the run
           starts) --- use the **median** of those standing heights.  Standing
           posture is the closest representation of the player's true height.
        2. Otherwise --- use the **90th percentile** of all valid heights, which
           picks the most-upright frames even during running.
        """
        if len(heights) == 0 or np.max(heights) == 0:
            return 0.0

        median_h = np.median(heights)
        valid = heights > median_h * 0.4                                   

        if standing_mask is not None and np.sum(standing_mask & valid) >= 3:
            ref_px = float(np.median(heights[standing_mask & valid]))
        else:
            pool = heights[valid] if np.any(valid) else heights
            ref_px = float(np.percentile(pool, 90))

        return self.user_height_m / ref_px if ref_px > 0 else 0.0

                                                                        
                             
                                                                        

    def _detect_running_phase(self, frames, smooth_xs, smooth_ys, scale):
        """
        Return *(start_idx, end_idx)* of the sustained running phase.

        Uses two complementary onset detectors and picks the earlier:

        A) **Sustained-velocity** --- median-filtered velocity must exceed
           ``_MOTION_THRESH_MS`` for ``_onset_frames`` consecutive frames.
        B) **Displacement gate** --- cumulative displacement must exceed
           ``user_height * 0.3`` (--- 0.5 m).  Once triggered, backtrack to
           the last near-stationary frame.

        Method B catches the case where the player starts running at t = 0
        and the velocity-based detector is slightly delayed by smoothing.
        """
        n = len(smooth_xs)
        if n < 3:
            return 0, n - 1

                                       
        vel = np.zeros(n)
        for i in range(1, n):
            dt = max(1, frames[i] - frames[i - 1]) / self.fps
            dx = (smooth_xs[i] - smooth_xs[i - 1]) * scale
            dy = (smooth_ys[i] - smooth_ys[i - 1]) * scale
            vel[i] = np.sqrt(dx ** 2 + dy ** 2) / dt

                                                    
        k = min(7, n if n % 2 else n - 1)
        sv = medfilt(vel, k) if k >= 3 else vel.copy()
        moving = sv > self._MOTION_THRESH_MS
        onset = self._onset_frames

        start_a = n                       
        run_cnt = 0
        for i in range(n):
            if moving[i]:
                run_cnt += 1
                if run_cnt >= onset:
                    start_a = i - run_cnt + 1
                    break
            else:
                run_cnt = 0

                                             
        gate_m = self.user_height_m * 0.3
        cum_m = 0.0
        gate_idx = n
        for i in range(1, n):
            dx = (smooth_xs[i] - smooth_xs[i - 1]) * scale
            dy = (smooth_ys[i] - smooth_ys[i - 1]) * scale
            cum_m += np.sqrt(dx ** 2 + dy ** 2)
            if cum_m >= gate_m:
                gate_idx = i
                break

                                                                 
        start_b = 0
        for j in range(gate_idx, -1, -1):
            if vel[j] < 0.3:
                start_b = min(j + 1, n - 1)
                break

        start = min(start_a, start_b)

                                                
        end = n - 1
        run_cnt = 0
        for i in range(n - 1, -1, -1):
            if moving[i]:
                run_cnt += 1
                if run_cnt >= onset:
                    end = min(i + run_cnt - 1, n - 1)
                    break
            else:
                run_cnt = 0

        return start, end

                                                                        
                                  
                                                                        

    @staticmethod
    def _dominant_direction(smooth_xs, smooth_ys, start, end):
        """Unit vector along the overall line of travel."""
        dx = smooth_xs[end] - smooth_xs[start]
        dy = smooth_ys[end] - smooth_ys[start]
        mag = np.sqrt(dx ** 2 + dy ** 2)
        if mag < 1e-6:
            return np.array([1.0, 0.0])
        return np.array([dx, dy]) / mag

                                                                        
                      
                                                                        

    def calculate_metrics(self, track_points, hip_data=None):
        empty = {
            'top_speed_kmh': 0, 'avg_speed_kmh': 0,
            'top_speed_ms':  0, 'avg_speed_ms':  0,
            'top_accel':     0, 'pace_score':    0,
            'total_distance_m': 0,
                                         
            'top_speed': 0, 'avg_speed': 0,
            'running_start_frame': 0, 'running_end_frame': 0,
        }

        if len(track_points) < 2:
            return [], [], [], empty

        pts = self.preprocess_tracks(track_points)

        frames = np.array([p[0] for p in pts])
        cx     = np.array([p[1] + p[3] / 2 for p in pts])             
        by     = np.array([p[2] + p[4]     for p in pts])                    
        hs     = np.array([p[4] for p in pts], dtype=float)
        n      = len(cx)

                                                                          
                                                   
        hip_count = 0
        if hip_data:
            for i in range(n):
                fidx = int(frames[i])
                if fidx in hip_data:
                    cx[i] = hip_data[fidx][0]
                    by[i] = hip_data[fidx][1]
                    hip_count += 1

                                                        
        win = max(5, int(0.3 * self.fps))
        if win % 2 == 0:
            win += 1
        win = min(win, n if n % 2 else n - 1)

        if win >= 5 and n >= win:
            sx = savgol_filter(cx, win, 3)
            sy = savgol_filter(by, win, 3)
        else:
            sx, sy = cx.copy(), by.copy()

                                                           
        rough_scale = self._compute_reference_scale(hs)
        if rough_scale == 0:
            return [0.0] * n, [0.0] * n, [0.0] * n, empty

        run_start, run_end = self._detect_running_phase(
            frames, sx, sy, rough_scale
        )

                                                                   
        standing = np.zeros(n, dtype=bool)
        if run_start >= 3:
            standing[:run_start] = True
        scale = self._compute_reference_scale(hs, standing) or rough_scale

                                                   
        direction = self._dominant_direction(sx, sy, run_start, run_end)

                                                                      
        raw_v = [0.0]
        for i in range(1, n):
            dt = max(1, frames[i] - frames[i - 1]) / self.fps
            d_px = np.array([sx[i] - sx[i - 1], sy[i] - sy[i - 1]])
                                                                           
            projected = max(0.0, float(np.dot(d_px, direction)))
            dist_m = projected * scale
            v = min(dist_m / dt, self._SPEED_CEILING_MS)
            raw_v.append(v)

                                                          
                                                                            
                                                                        
                                                                       
                                           
        RAMP_FRAMES = 3
        if run_start + RAMP_FRAMES < n:
            for i in range(run_start, min(run_start + RAMP_FRAMES, n)):
                lo = max(run_start, i - RAMP_FRAMES + 1)
                raw_v[i] = float(np.mean(raw_v[lo:i + 1]))

                                                                
                                                                      
        raw_arr = np.array(raw_v)
        med_k = max(5, int(round(0.17 * self.fps)))
        if med_k % 2 == 0:
            med_k += 1
        med_k = min(med_k, n if n % 2 else n - 1)
        local_med = medfilt(raw_arr, med_k) if n >= 3 else raw_arr.copy()
        for i in range(1, n):
            if local_med[i] > 0.5 and raw_arr[i] > 4.0 * local_med[i]:
                raw_v[i] = float(local_med[i])

                                                      
                                                                              
                                                    
        _fps_ref = 30.0
        alpha_up_ref, alpha_down_ref = 0.50, 0.30
        r = _fps_ref / self.fps
        alpha_up   = 1.0 - (1.0 - alpha_up_ref)   ** r
        alpha_down = 1.0 - (1.0 - alpha_down_ref)  ** r

        v_ms = [raw_v[0]]
        for i in range(1, n):
            prev = v_ms[-1]
            a = alpha_up if raw_v[i] >= prev else alpha_down
            v_ms.append(a * raw_v[i] + (1 - a) * prev)

        v_kmh = [s * 3.6 for s in v_ms]

                                    
        acc = [0.0]
        for i in range(1, n):
            dt = max(1, frames[i] - frames[i - 1]) / self.fps
            acc.append((v_ms[i] - v_ms[i - 1]) / dt)

                                            
        rs = max(run_start, 1)                                      
        re = min(run_end + 1, n)
        rv_kmh = v_kmh[rs:re] or v_kmh
        rv_ms  = v_ms[rs:re]  or v_ms
        rv_acc = acc[rs:re]    or acc

        top_kmh = float(np.max(rv_kmh))
        top_ms  = float(np.max(rv_ms))
        top_acc = float(np.max(rv_acc))

                                                                          
        if run_end > run_start:
            total_dist = 0.0
            for i in range(run_start + 1, min(run_end + 1, n)):
                d_px = np.array([sx[i] - sx[i - 1], sy[i] - sy[i - 1]])
                total_dist += max(0.0, float(np.dot(d_px, direction))) * scale
            total_time = (frames[run_end] - frames[run_start]) / self.fps
            if total_time > 0:
                avg_ms  = total_dist / total_time
                avg_kmh = avg_ms * 3.6
            else:
                avg_kmh = float(np.mean(rv_kmh))
                avg_ms  = float(np.mean(rv_ms))
        else:
            avg_kmh = float(np.mean(rv_kmh))
            avg_ms  = float(np.mean(rv_ms))

                                         
        sp = min(top_kmh / 36.0, 1.0) * 100
        ap = min(top_acc / 6.0, 1.0) * 100
        pace = int(30 + ((sp * 0.7 + ap * 0.3) / 100) * 69)

                                      
        if run_end > run_start:
            run_dist = total_dist
        else:
            run_dist = 0.0

        metrics = {
            'top_speed_kmh': top_kmh,
            'avg_speed_kmh': avg_kmh,
            'top_speed_ms':  top_ms,
            'avg_speed_ms':  avg_ms,
            'top_accel':     top_acc,
            'pace_score':    pace,
            'total_distance_m': run_dist,
                                         
            'top_speed': top_kmh,
            'avg_speed': avg_kmh,
            'running_start_frame': int(frames[run_start]),
            'running_end_frame':   int(frames[min(run_end, n - 1)]),
            'hip_coverage': hip_count / n if n > 0 else 0,
        }

        return v_kmh, acc, v_ms, metrics
