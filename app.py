import os
import gc
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime
from pathlib import Path

current_file_path = Path(__file__).resolve()
from pace_service import PaceService

BASE_DIR = current_file_path.parent
TEMP_DIR = BASE_DIR / "temp"
LOG_DIR = BASE_DIR / "logs"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

st.set_page_config(page_title="Skills Analysis: Pace", layout="wide")

def load_css():
    possible_paths = [
        BASE_DIR / "assets" / "style.css"
    ]
    
    custom_css = """
    <style>
        .stProgress > div > div > div > div { height: 25px; background-color: #4CAF50; }
        .block-container { padding-top: 2rem; }
        video { border-radius: 8px; margin-bottom: 10px; }
        .metric-container { background: #1E1E1E; padding: 15px; border-radius: 10px; }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)

    for css_path in possible_paths:
        if css_path.exists():
            with open(css_path, encoding='utf-8') as f:
                st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
            break

load_css()

def display_stats_grid(stats):
    cards_html = ""
    for label, value, color in stats:
        cards_html += f"""
        <div class='stat-box {color}'>
            <div class='stat-value'>{value}</div>
            <div class='stat-label'>{label}</div>
        </div>"""
    st.markdown(f"<div class='stat-container'>{cards_html}</div>", unsafe_allow_html=True)

def display_header():
    st.markdown("""
    <style>
        @keyframes float {
            0%, 100% { transform: translateY(0px); }
            50% { transform: translateY(-10px); }
        }
        
        .hero-title {
            font-size: 3rem;
            font-weight: 900;
            text-align: center;
            color: #38ef7d;
            animation: float 3s ease-in-out infinite;
            margin: 30px 0 20px 0;
            letter-spacing: 2px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-family: 'Arial Black', sans-serif;
            position: relative;
            text-shadow: none;
        }
        
        .hero-title:hover {
            transform: scale(1.05) translateY(-5px);
            letter-spacing: 4px;
            color: #8affb5;
        }
        
        .subtitle {
            text-align: center;
            color: #bbb;
            font-size: 1.2rem;
            margin-bottom: 50px;
            letter-spacing: 1px;
            font-weight: 400;
            animation: float 4s ease-in-out infinite;
        }
        
        .hero-container {
            padding: 20px 0 30px 0;
            border-bottom: 2px solid rgba(56, 239, 125, 0.3);
            margin-bottom: 30px;
            background: linear-gradient(180deg, rgba(0,0,0,0.3) 0%, rgba(0,0,0,0) 100%);
        }
    </style>
    <div class='hero-container'>
        <h1 class='hero-title'>PACE SKILL ANALYSIS</h1>
        <p class='subtitle'>Elite Performance Tracking & Biomechanics Analysis</p>
    </div>
    """, unsafe_allow_html=True)

def display_section_header(title):
    st.markdown(f"<div class='section-header'>{title}</div>", unsafe_allow_html=True)

@st.cache_resource
def get_service():
    model_path = BASE_DIR / "models" / "football_yolo_tuned.pt"
    return PaceService(str(model_path))

service = get_service()

def main():
    display_header()

    tab_single, tab_batch = st.tabs(["SINGLE ANALYSIS", "BATCH PROCESSOR"])

    with tab_single:
        display_section_header("1. Analysis Configuration")

        with st.container():
            uploaded_file = st.file_uploader("Drop Match Footage Here (MP4, MOV)", type=['mp4', 'mov', 'avi'])
            
            input_path = None
            if uploaded_file:
                input_path = TEMP_DIR / "input_speed.mp4"
                with open(input_path, "wb") as f:
                    f.write(uploaded_file.read())
                
                st.markdown("### Input Preview")
                
                vid_c1, vid_c2, vid_c3 = st.columns([3, 2, 3])
                with vid_c2:
                    st.video(str(input_path))
                
                if uploaded_file.name.lower().endswith('.avi'):
                    st.warning(".AVI files may not play in browser previews, but analysis will still work.")

            st.markdown("<br>", unsafe_allow_html=True)

            c1, c2, c3 = st.columns([1, 1, 1]) 
            with c2:
                user_height = st.number_input("Player Height (cm)", min_value=120, max_value=220, value=180)
                st.caption("Height is used to calibrate the pixel-to-meter ratio.")

        if input_path:
            st.markdown("<br>", unsafe_allow_html=True)
            
            b1, b2, b3 = st.columns([1, 2, 1])
            with b2:
                run_btn = st.button("INITIALIZE TRACKING ENGINE", type="primary")
                progress_placeholder = st.empty()

            if run_btn:
                display_section_header("2. Processing Pipeline")
                
                output_path = TEMP_DIR / "output_speed.mp4"

                with progress_placeholder.container():
                    progress_bar = st.progress(0, text="Starting analysis pipeline...")

                def on_progress(frac, msg):
                    pct = int(min(frac, 1.0) * 100)
                    progress_bar.progress(min(frac, 1.0), text=f"[{pct}%] {msg}")

                result_data = service.process_content(str(input_path), user_height, str(output_path), on_progress)

                progress_bar.progress(1.0, text="Analysis complete!")
                
                if result_data:
                    st.session_state['res'] = result_data
                else:
                    st.error("No player detected (ID 1 missing). Ensure the player is visible.")

        if 'res' in st.session_state:
            res = st.session_state['res']
            stats = res['stats']

                                             
            coverage = stats.get('track_coverage', 1.0)
            hip_cov  = stats.get('hip_coverage', 0)

            if coverage < 0.30:
                st.error(
                    "**Unreliable result — player barely detected** "
                    f"(tracked in only {coverage*100:.0f}% of frames).  "
                    "The video may have poor lighting, excessive motion blur, "
                    "or the player is too small / occluded.  "
                    "Please try re-recording with better conditions."
                )
            elif coverage < 0.55:
                st.warning(
                    f"**Low tracking confidence** — player detected in only "
                    f"{coverage*100:.0f}% of frames.  Results may be inaccurate."
                )
            
            display_section_header("3. Performance Metrics")
            
            display_stats_grid([
                ("FIFA Pace Score", f"{stats['pace_score']}", "box-green"),
                ("Average Speed", f"{stats['avg_speed']:.2f} <span style='font-size:1.2rem'>km/h</span>", "box-orange"),
                ("Average Speed", f"{stats.get('avg_speed_ms', stats['avg_speed']/3.6):.2f} <span style='font-size:1.2rem'>m/s</span>", "box-orange"),
                ("Top Speed", f"{stats['top_speed']:.2f} <span style='font-size:1.2rem'>km/h</span>", "box-purple"),
                ("Top Speed", f"{stats.get('top_speed_ms', stats['top_speed']/3.6):.2f} <span style='font-size:1.2rem'>m/s</span>", "box-purple"),
                ("Top Acceleration", f"{stats['top_accel']:.2f} <span style='font-size:1.2rem'>m/s²</span>", "box-blue"),
                ("Total Distance", f"{stats.get('total_distance_m', 0):.2f} <span style='font-size:1.2rem'>m</span>", "box-green"),
            ])

            rc1, rc2 = st.columns([1, 1], gap="large")
            
            with rc1:
                st.markdown("### Velocity Curve")
                fig_s, ax_s = plt.subplots(figsize=(8, 4))
                ax_s.plot(res['speeds'], color='#38ef7d', linewidth=2.5)
                ax_s.fill_between(range(len(res['speeds'])), res['speeds'], color='#38ef7d', alpha=0.1)
                
                fig_s.patch.set_facecolor('#1e1e1e')
                ax_s.set_facecolor('#1e1e1e')
                ax_s.grid(color='#333', linestyle='--', linewidth=0.5)
                ax_s.tick_params(colors='#aaa', labelsize=9)
                ax_s.set_ylabel("Speed (km/h)", color='#aaa', fontsize=10)
                ax_s.set_xlabel("Frames", color='#aaa', fontsize=10)
                for spine in ax_s.spines.values(): spine.set_color('#444')
                st.pyplot(fig_s)

            with rc2:
                st.markdown("### Visual Analysis")
                
                original_video = res['vid']
                
                out_c1, out_c2, out_c3 = st.columns([1, 10, 1])
                with out_c2:
                    try:
                        st.video(str(original_video))
                    except Exception as e:
                        st.warning(f"Preview unavailable. Use download button below.")
                
                try:
                    with open(original_video, "rb") as file:
                        st.download_button(
                            label="DOWNLOAD ANALYZED VIDEO",
                            data=file.read(),
                            file_name="pro_scout_analysis.mp4",
                            mime="video/mp4"
                        )
                except Exception:
                    st.error("Download unavailable. Video file may be corrupted.")

                                                                      
                          
                                                                      
    with tab_batch:
        display_section_header("Batch Pace Processor")

        batch_height = st.number_input(
            "Player Height (cm) — applied to all videos",
            min_value=120, max_value=220, value=180,
            key="batch_pace_height",
        )

        batch_files = st.file_uploader(
            "Upload Pace Videos",
            type=['mp4', 'mov', 'avi'],
            accept_multiple_files=True,
            key="batch_pace_files",
        )

        if not batch_files:
            st.info(
                "Upload one or more videos above. "
                "You can add files in multiple rounds before processing."
            )
        else:
            st.write(f"**{len(batch_files)}** video(s) queued")

            if st.button("RUN PACE BATCH", type="primary", key="run_pace_batch"):
                prog_bar = st.progress(0)
                status_txt = st.empty()
                video_progress = st.empty()
                rows = []
                columns = [
                    "Filename", "Status",
                    "Pace Score", "Avg Speed (km/h)", "Avg Speed (m/s)",
                    "Top Speed (km/h)", "Top Speed (m/s)",
                    "Top Accel (m/s²)", "Total Distance (m)",
                    "Track Coverage", "Error",
                ]
                process_temp = str(TEMP_DIR / "batch_pace_input.mp4")
                out_temp = str(TEMP_DIR / "batch_pace_output.mp4")

                for idx, vf in enumerate(batch_files):
                    status_txt.markdown(
                        f"**Processing:** `{vf.name}` ({idx+1}/{len(batch_files)})"
                    )
                    vf.seek(0)
                    with open(process_temp, "wb") as f:
                        f.write(vf.read())

                    try:
                        def _batch_progress(frac, msg):
                            pct = int(min(frac, 1.0) * 100)
                            video_progress.markdown(
                                f"Current: **{vf.name}** — [{pct}%] {msg}"
                            )

                        result = service.process_content(
                            process_temp, batch_height, out_temp,
                            progress_callback=_batch_progress,
                        )

                        if result is None:
                            rows.append([
                                vf.name, "NO_PLAYER",
                                "", "", "", "", "", "", "", "",
                                "No player detected (ID 1 missing)",
                            ])
                        else:
                            s = result['stats']
                            rows.append([
                                vf.name, "OK",
                                s.get('pace_score', ''),
                                f"{s.get('avg_speed', 0):.2f}",
                                f"{s.get('avg_speed_ms', s.get('avg_speed', 0)/3.6):.2f}",
                                f"{s.get('top_speed', 0):.2f}",
                                f"{s.get('top_speed_ms', s.get('top_speed', 0)/3.6):.2f}",
                                f"{s.get('top_accel', 0):.2f}",
                                f"{s.get('total_distance_m', 0):.2f}",
                                f"{s.get('track_coverage', 0):.2f}",
                                "",
                            ])
                    except Exception as e:
                        rows.append([
                            vf.name, "ERROR",
                            "", "", "", "", "", "", "", "",
                            str(e),
                        ])
                    finally:
                        for p in [process_temp, out_temp]:
                            try:
                                os.remove(p)
                            except OSError:
                                pass
                        gc.collect()

                    prog_bar.progress((idx + 1) / len(batch_files))

                status_txt.success(
                    f"Batch complete — {len(batch_files)} video(s) processed."
                )
                video_progress.markdown("Current: **Completed**")

                               
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                csv_path = LOG_DIR / f"batch_pace_{stamp}.csv"
                df = pd.DataFrame(rows, columns=columns)
                df.to_csv(str(csv_path), index=False)

                st.dataframe(df, use_container_width=True)

                with open(csv_path, "rb") as f:
                    st.download_button(
                        "Download Pace Batch Log (CSV)",
                        f.read(),
                        file_name=csv_path.name,
                        mime="text/csv",
                        key="dl_batch_pace",
                    )

if __name__ == "__main__":
    main()