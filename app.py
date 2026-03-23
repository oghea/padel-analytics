""" Streamlit dashboard to interact with the data collected """

import cv2
import numpy as np
import os
import shutil
import subprocess
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import supervision as sv
from trackers import (
    Keypoint,
    Keypoints,
    PlayerTracker,
    PlayerKeypointsTracker,
    BallTracker,
    KeypointsTracker,
    TrackingRunner,
)
from analytics import DataAnalytics
from visualizations.padel_court import padel_court_2d
from config import *

if not shutil.which("ffmpeg"):
    st.error("ffmpeg is required but not found. Please install ffmpeg.")
    st.stop()

COLLECT_DATA = True


@st.fragment
def velocity_estimator():
    """Ball velocity estimator using BallVelocityEstimator with projected court."""
    from analytics.estimate_velocity import BallVelocityEstimator, BallVelocity, BallVelocityData, ImpactType

    video_info = st.session_state["video_info"]
    projected_court = st.session_state["projected_court"]

    if video_info is None or projected_court is None:
        st.error("Video info or projected court not available. Please run analysis first.")
        st.stop()

    # Use cv2 to extract frames
    cap = cv2.VideoCapture("tmp.mp4")
    if not cap.isOpened():
        st.error("Cannot open video file.")
        st.stop()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_index = st.slider(
        "Frames",
        0,
        total_frames - 1,
        0,
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    if ret:
        st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    with st.form("choose-frames"):
        frame_index_t0 = st.number_input(
            "First frame: ",
            min_value=0,
            max_value=total_frames - 1,
        )
        frame_index_t1 = st.number_input(
            "Second frame: ",
            min_value=1,
            max_value=total_frames - 1,
        )
        impact_type_ch = st.radio(
            "Impact type: ",
            options=["Floor", "Player"],
        )
        get_Vz = st.radio(
            "Consider difference in ball altitude: ",
            options=[False, True],
        )
        estimate = st.form_submit_button("Calculate velocity")

    if estimate:
        if frame_index_t0 >= frame_index_t1:
            st.error("First frame must be before second frame.")
            st.stop()

        if st.session_state["players_tracker"] is None:
            st.error("Data missing. Please run analysis first.")
            st.stop()

        estimator = BallVelocityEstimator(
            source_video_fps=video_info.fps,
            projected_court=projected_court,
            players_detections=st.session_state["players_tracker"].results.predictions,
            ball_detections=st.session_state["ball_tracker"].results.predictions,
            keypoints_detections=st.session_state["keypoints_tracker"].results.predictions,
        )

        if impact_type_ch == "Floor":
            impact_type = ImpactType.FLOOR
        else:
            impact_type = ImpactType.RACKET

        try:
            ball_velocity_data, ball_velocity = estimator.estimate_velocity(
                frame_index_t0, frame_index_t1, impact_type, get_Vz=get_Vz,
            )
        except ValueError as e:
            st.error(str(e))
            st.stop()

        # Show speed metrics
        col_ms, col_kmh = st.columns(2)
        with col_ms:
            st.metric("Speed (m/s)", f"{ball_velocity.norm:.2f}")
        with col_kmh:
            st.metric("Speed (km/h)", f"{ball_velocity.norm * 3.6:.2f}")

        st.write(f"Vx: {ball_velocity.vx:.2f} m/s, Vy: {ball_velocity.vy:.2f} m/s")

        # Draw velocity arrow on frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_t0)
        ret_t0, frame_t0 = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index_t1)
        ret_t1, frame_t1 = cap.read()
        if ret_t0 and ret_t1:
            annotated = ball_velocity_data.draw_velocity(frame_t0, frame_t1)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))

        # 2D court trajectory plot
        padel_court = padel_court_2d()
        padel_court.add_trace(
            go.Scatter(
                x=[
                    ball_velocity_data.position_t0_proj[0],
                    ball_velocity_data.position_t1_proj[0],
                ],
                y=[
                    ball_velocity_data.position_t0_proj[1] * -1,
                    ball_velocity_data.position_t1_proj[1] * -1,
                ],
                marker=dict(
                    size=10,
                    symbol="arrow-bar-up",
                    angleref="previous",
                ),
            )
        )
        st.plotly_chart(padel_court)

    cap.release()


if "video" not in st.session_state:
    st.session_state["video"] = None

if "df" not in st.session_state:
    st.session_state["df"] = None

if "fixed_keypoints_detection" not in st.session_state:
    st.session_state["fixed_keypoints_detection"] = None

if "players_keypoints_tracker" not in st.session_state:
    st.session_state["players_keypoints_tracker"] = None

if "players_tracker" not in st.session_state:
    st.session_state["players_tracker"] = None

if "ball_tracker" not in st.session_state:
    st.session_state["ball_tracker"] = None

if "keypoints_tracker" not in st.session_state:
    st.session_state["keypoints_tracker"] = None

if "runner" not in st.session_state:
    st.session_state["runner"] = None

if "projected_court" not in st.session_state:
    st.session_state["projected_court"] = None

if "video_info" not in st.session_state:
    st.session_state["video_info"] = None

st.title("Padel Analytics")

with st.form("run-video"):
    upload_video_path = st.text_input(
        "Upload video: ",
        INPUT_VIDEO_PATH,
    )
    upload_video = st.form_submit_button("Upload")

if upload_video or st.session_state["video"] is not None:

    if upload_video:
        st.session_state["df"] = None
        result = subprocess.run(
            ["ffmpeg", "-y", "-i", upload_video_path, "-vcodec", "libx264", "tmp.mp4"],
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            st.error(f"ffmpeg transcoding failed: {result.stderr[:500]}")
            st.stop()

    if not os.path.exists("tmp.mp4"):
        st.warning("Please upload a video first.")
        st.stop()

    if st.session_state["df"] is None:

        # ── Auto court detection ──────────────────────────────────
        auto_detected_keypoints = None
        auto_detect_confidence = 0.0

        with st.spinner("Detecting court keypoints ..."):
            model_path = KEYPOINTS_TRACKER_MODEL
            if not os.path.exists(model_path):
                st.error(f"Court keypoints model not found at {model_path}")
                st.stop()

            detector = KeypointsTracker(
                model_path=model_path,
                batch_size=KEYPOINTS_TRACKER_BATCH_SIZE,
                model_type="yolo",
                fixed_keypoints_detection=None,
            )

            cap = cv2.VideoCapture("tmp.mp4")
            ret, first_frame = cap.read()
            cap.release()

            if not ret:
                st.error("Could not read first frame from video.")
                st.stop()

            auto_detected_keypoints, auto_detect_confidence = detector.detect_single_frame(first_frame)

        # If low confidence, show preview for user to accept/reject
        if auto_detect_confidence < AUTO_DETECT_CONFIDENCE_THRESHOLD:
            st.warning(
                f"Auto-detection confidence is low ({auto_detect_confidence:.2f}). "
                f"Threshold: {AUTO_DETECT_CONFIDENCE_THRESHOLD}"
            )
            # Draw detected points on first frame
            preview = first_frame.copy()
            for idx, kp in enumerate(auto_detected_keypoints):
                pt = (int(kp[0]), int(kp[1]))
                cv2.circle(preview, pt, 8, (0, 255, 0), -1)
                cv2.putText(preview, str(idx), (pt[0] + 10, pt[1] - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Detected court keypoints")

            col_accept, col_reject = st.columns(2)
            with col_accept:
                accept = st.button("Accept keypoints")
            with col_reject:
                reject = st.button("Reject keypoints")

            if reject:
                st.error("Court detection rejected. Please provide a video with a clearer court view.")
                st.stop()
            if not accept:
                st.info("Please accept or reject the detected keypoints to continue.")
                st.stop()

        SELECTED_KEYPOINTS = auto_detected_keypoints

        with st.spinner("Analysing video ..."):

            video_info = sv.VideoInfo.from_video_path(video_path="tmp.mp4")
            fps, w, h, total_frames = (
                video_info.fps,
                video_info.width,
                video_info.height,
                video_info.total_frames,
            )

            st.session_state["fixed_keypoints_detection"] = Keypoints(
                [
                    Keypoint(
                        id=i,
                        xy=tuple(float(x) for x in v)
                    )
                    for i, v in enumerate(SELECTED_KEYPOINTS)
                ]
            )

            keypoints_array = np.array(SELECTED_KEYPOINTS)
            # Polygon to filter person detections inside padel court
            polygon_zone = sv.PolygonZone(
                np.concatenate(
                    (
                        np.expand_dims(keypoints_array[0], axis=0),
                        np.expand_dims(keypoints_array[1], axis=0),
                        np.expand_dims(keypoints_array[-1], axis=0),
                        np.expand_dims(keypoints_array[-2], axis=0),
                    ),
                    axis=0
                ),
            )

            # Instantiate trackers
            st.session_state["players_tracker"] = PlayerTracker(
                PLAYERS_TRACKER_MODEL,
                polygon_zone,
                batch_size=PLAYERS_TRACKER_BATCH_SIZE,
                annotator=PLAYERS_TRACKER_ANNOTATOR,
                show_confidence=True,
                load_path=PLAYERS_TRACKER_LOAD_PATH,
                save_path=PLAYERS_TRACKER_SAVE_PATH,
            )

            st.session_state["player_keypoints_tracker"] = PlayerKeypointsTracker(
                PLAYERS_KEYPOINTS_TRACKER_MODEL,
                train_image_size=PLAYERS_KEYPOINTS_TRACKER_TRAIN_IMAGE_SIZE,
                batch_size=PLAYERS_KEYPOINTS_TRACKER_BATCH_SIZE,
                load_path=PLAYERS_KEYPOINTS_TRACKER_LOAD_PATH,
                save_path=PLAYERS_KEYPOINTS_TRACKER_SAVE_PATH,
            )

            st.session_state["ball_tracker"] = BallTracker(
                BALL_TRACKER_MODEL,
                BALL_TRACKER_INPAINT_MODEL,
                batch_size=BALL_TRACKER_BATCH_SIZE,
                median_max_sample_num=BALL_TRACKER_MEDIAN_MAX_SAMPLE_NUM,
                median=None,
                load_path=BALL_TRACKER_LOAD_PATH,
                save_path=BALL_TRACKER_SAVE_PATH,
            )

            st.session_state["keypoints_tracker"] = KeypointsTracker(
                model_path=KEYPOINTS_TRACKER_MODEL,
                batch_size=KEYPOINTS_TRACKER_BATCH_SIZE,
                model_type=KEYPOINTS_TRACKER_MODEL_TYPE,
                fixed_keypoints_detection=st.session_state["fixed_keypoints_detection"],
                load_path=KEYPOINTS_TRACKER_LOAD_PATH,
                save_path=KEYPOINTS_TRACKER_SAVE_PATH,
            )

            runner = TrackingRunner(
                trackers=[
                    st.session_state["players_tracker"],
                    st.session_state["player_keypoints_tracker"],
                    st.session_state["ball_tracker"],
                    st.session_state["keypoints_tracker"],
                ],
                video_path="tmp.mp4",
                inference_path=OUTPUT_VIDEO_PATH,
                start=0,
                end=MAX_FRAMES,
                collect_data=COLLECT_DATA,
            )

            runner.run()

            st.session_state["runner"] = runner
            st.session_state["projected_court"] = runner.projected_court
            st.session_state["video_info"] = runner.video_info

            st.session_state["df"] = runner.data_analytics.into_dataframe(
                runner.video_info.fps,
            )

            # Transcode results video to H.264 for web playback
            transcode_result = subprocess.run(
                ["ffmpeg", "-y", "-i", "results.mp4", "-vcodec", "libx264", "results_web.mp4"],
                capture_output=True,
                text=True,
            )
            if transcode_result.returncode != 0:
                st.warning(f"Could not transcode results video: {transcode_result.stderr[:300]}")

            st.success("Done.")

    st.session_state["video"] = "tmp.mp4"

    # Display original and annotated video side-by-side
    st.subheader("Video")
    vid_col1, vid_col2 = st.columns(2)
    with vid_col1:
        st.caption("Original")
        st.video("tmp.mp4")
    with vid_col2:
        st.caption("Annotated")
        if os.path.exists("results_web.mp4"):
            st.video("results_web.mp4")
        elif os.path.exists("results.mp4"):
            st.video("results.mp4")
        else:
            st.info("Annotated video not available yet.")

    estimate_velocity_cb = st.checkbox("Calculate Ball Velocity")
    if estimate_velocity_cb:
        st.write("Select a frame to calculate ball velocity:")
        velocity_estimator()

    if st.session_state["df"] is not None:
        st.header("Collected data")
        st.write("First 5 rows")
        st.dataframe(st.session_state["df"].head())
        st.markdown(f"- Number of rows: {len(st.session_state['df'])}")

        velocity_type_choice = st.radio(
            "Type",
            ["Horizontal", "Vertical", "Absolute"],
        )
        velocity_type_mapper = {
            "Horizontal": "x",
            "Vertical": "y",
            "Absolute": "norm",
        }
        velocity_type = velocity_type_mapper[velocity_type_choice]
        fig = go.Figure()
        padel_court = padel_court_2d()
        for player_id in (1, 2, 3, 4):
            fig.add_trace(
                go.Scatter(
                    x=st.session_state["df"]["time"],
                    y=np.abs(
                        st.session_state["df"][
                            f"player{player_id}_V{velocity_type}4"
                        ].to_numpy()
                    ),
                    mode='lines',
                    name=f'Player {player_id}',
                ),
            )

        players_data = {
            "player_id": [],
            "total_distance_m": [],
            "mean_velocity_km/h": [],
            "maximum_velocity_km/h": [],
        }
        for player_id in (1, 2, 3, 4):
            players_data["player_id"].append(player_id)
            players_data["total_distance_m"].append(
                st.session_state["df"][
                    f"player{player_id}_distance"
                ].sum()
            )
            players_data["mean_velocity_km/h"].append(
                st.session_state["df"][
                    f"player{player_id}_V{velocity_type}4"
                ].abs().mean() * 3.6,
            )
            players_data["maximum_velocity_km/h"].append(
                st.session_state["df"][
                    f"player{player_id}_V{velocity_type}4"
                ].abs().max() * 3.6,
            )

        st.dataframe(pd.DataFrame(players_data).set_index("player_id"))

        st.subheader("Players velocity as a function of time")

        st.plotly_chart(fig)

        st.subheader("Analyze players position, velocity and acceleration")

        col1, col2 = st.columns((1, 1))

        with col1:
            player_choice = st.radio("Player: ", options=[1, 2, 3, 4])

        with col2:
            min_value = st.session_state["df"][
                f"player{player_choice}_V{velocity_type}4"
            ].abs().min()
            max_value = st.session_state["df"][
                f"player{player_choice}_V{velocity_type}4"
            ].abs().max()
            velocity_interval = st.slider(
                "Velocity Interval",
                min_value,
                max_value,
                (min_value, max_value),
            )

        st.session_state["df"]["QUERY_VELOCITY"] = st.session_state["df"][
            f"player{player_choice}_V{velocity_type}4"
        ].abs()
        min_choice = velocity_interval[0]
        max_choice = velocity_interval[1]
        df_scatter = st.session_state["df"].query(
            "@min_choice <= QUERY_VELOCITY <= @max_choice"
        )

        padel_court.add_trace(
            go.Scatter(
                x=df_scatter[f"player{player_choice}_x"],
                y=df_scatter[f"player{player_choice}_y"] * -1,
                mode="markers",
                name=f"Player {player_choice}",
                text=df_scatter[
                    f"player{player_choice}_V{velocity_type}4"
                ].abs() * 3.6,
                marker=dict(
                    color=df_scatter[
                            f"player{player_choice}_V{velocity_type}4"
                    ].abs() * 3.6,
                    size=12,
                    showscale=True,
                    colorscale="jet",
                    cmin=min_value * 3.6,
                    cmax=max_value * 3.6,
                )
            )
        )

        st.plotly_chart(padel_court)

        padel_court = padel_court_2d()
        time_span = st.slider(
            "Time Interval",
            0.0,
            st.session_state["df"]["time"].max(),
        )
        df_time = st.session_state["df"].query(
            "time <= @time_span"
        )
        padel_court.add_trace(
            go.Scatter(
                x=df_time[f"player{player_choice}_x"],
                y=df_time[f"player{player_choice}_y"] * -1,
                mode="markers",
                name=f"Player {player_choice}",
                text=df_time[
                    f"player{player_choice}_V{velocity_type}4"
                ].abs() * 3.6,
                marker=dict(
                    color=df_time[
                            f"player{player_choice}_V{velocity_type}4"
                    ].abs() * 3.6,
                    size=12,
                    showscale=True,
                    colorscale="jet",
                    cmin=min_value * 3.6,
                    cmax=max_value * 3.6,
                )
            )
        )
        st.plotly_chart(padel_court)


        # ── Court Position Animation (Plotly native) ──────────────
        st.subheader("Court Position Animation")

        anim_col1, anim_col2 = st.columns((1, 1))
        with anim_col1:
            anim_player = st.radio(
                "Animation Player: ",
                options=[1, 2, 3, 4],
                key="anim_player",
            )
        with anim_col2:
            max_time = st.session_state["df"]["time"].max()
            max_window = min(30.0, max_time)
            anim_time_window = st.slider(
                "Animation Time Window (s)",
                0.0,
                max_time,
                (0.0, max_window),
                key="anim_time_window",
            )

        # Compute min/max velocity from the animation player's data
        anim_min_v = st.session_state["df"][
            f"player{anim_player}_V{velocity_type}4"
        ].abs().min()
        anim_max_v = st.session_state["df"][
            f"player{anim_player}_V{velocity_type}4"
        ].abs().max()

        df_anim = st.session_state["df"].query(
            "@anim_time_window[0] <= time <= @anim_time_window[1]"
        ).copy()

        if len(df_anim) > 0:
            # Use video fps for sampling
            vid_fps = st.session_state["video_info"].fps
            # Sample every N rows to keep animation smooth (target ~2 fps animation)
            sample_step = max(1, int(vid_fps / 2))
            df_anim_sampled = df_anim.iloc[::sample_step].reset_index(drop=True)

            # Build animation frames
            anim_frames = []
            for i in range(1, len(df_anim_sampled) + 1):
                subset = df_anim_sampled.iloc[:i]
                v_vals = subset[f"player{anim_player}_V{velocity_type}4"].abs() * 3.6
                anim_frames.append(
                    go.Frame(
                        data=[
                            go.Scatter(
                                x=subset[f"player{anim_player}_x"],
                                y=subset[f"player{anim_player}_y"] * -1,
                                mode="markers",
                                name=f"Player {anim_player}",
                                text=v_vals,
                                marker=dict(
                                    color=v_vals,
                                    size=12,
                                    showscale=True,
                                    colorscale="jet",
                                    cmin=anim_min_v * 3.6,
                                    cmax=anim_max_v * 3.6,
                                ),
                            )
                        ],
                        name=f"frame_{i}",
                    )
                )

            # Initial data (first point)
            first_row = df_anim_sampled.iloc[:1]
            first_v = first_row[f"player{anim_player}_V{velocity_type}4"].abs() * 3.6

            anim_court = padel_court_2d()
            anim_court.add_trace(
                go.Scatter(
                    x=first_row[f"player{anim_player}_x"],
                    y=first_row[f"player{anim_player}_y"] * -1,
                    mode="markers",
                    name=f"Player {anim_player}",
                    text=first_v,
                    marker=dict(
                        color=first_v,
                        size=12,
                        showscale=True,
                        colorscale="jet",
                        cmin=anim_min_v * 3.6,
                        cmax=anim_max_v * 3.6,
                    ),
                )
            )

            anim_court.frames = anim_frames

            # Add play/pause buttons and slider
            slider_steps = [
                dict(
                    args=[[f"frame_{i+1}"], dict(frame=dict(duration=100, redraw=True), mode="immediate")],
                    label=f"{df_anim_sampled.iloc[i]['time']:.1f}s",
                    method="animate",
                )
                for i in range(len(df_anim_sampled))
            ]

            anim_court.update_layout(
                updatemenus=[
                    dict(
                        type="buttons",
                        showactive=False,
                        x=0.1,
                        y=-0.15,
                        buttons=[
                            dict(
                                label="Play",
                                method="animate",
                                args=[
                                    None,
                                    dict(
                                        frame=dict(duration=100, redraw=True),
                                        fromcurrent=True,
                                        transition=dict(duration=0),
                                    ),
                                ],
                            ),
                            dict(
                                label="Pause",
                                method="animate",
                                args=[
                                    [None],
                                    dict(
                                        frame=dict(duration=0, redraw=False),
                                        mode="immediate",
                                        transition=dict(duration=0),
                                    ),
                                ],
                            ),
                        ],
                    )
                ],
                sliders=[
                    dict(
                        active=0,
                        steps=slider_steps,
                        x=0.1,
                        len=0.8,
                        currentvalue=dict(prefix="Time: "),
                    )
                ],
            )

            st.plotly_chart(anim_court, width="stretch")
        else:
            st.info("No data available in the selected time window.")

        # Shot Classification
        if st.session_state.get("runner") and st.session_state["runner"].shot_events:
            st.header("Shot Classification")

            shot_events = st.session_state["runner"].shot_events
            video_fps = st.session_state["video_info"].fps

            def _compute_shot_speed_kmh(event, fps):
                bm = event.ball_meters_window
                mid = len(bm) // 2
                if mid + 2 < len(bm) and bm[mid] and bm[mid + 2]:
                    dx = bm[mid+2][0] - bm[mid][0]
                    dy = bm[mid+2][1] - bm[mid][1]
                    dist = (dx**2 + dy**2) ** 0.5
                    dt = 2.0 / fps
                    return (dist / dt) * 3.6 if dt > 0 else 0.0
                return 0.0

            shot_data = []
            for event, shot_type in shot_events:
                shot_data.append({
                    "frame": event.frame,
                    "time": event.frame / video_fps,
                    "player_id": event.player_id,
                    "shot_type": shot_type.value,
                    "ball_speed_kmh": _compute_shot_speed_kmh(event, video_fps),
                    "player_x": event.player_position_proj_meters[0],
                    "player_y": event.player_position_proj_meters[1],
                    "player_court_zone": "net" if abs(event.player_position_proj_meters[1]) < 5.0 else "baseline",
                })

            shot_df = pd.DataFrame(shot_data)
            st.session_state["shot_events_df"] = shot_df

            # Stats table with totals
            st.subheader("Shot Distribution")
            if len(shot_df) > 0:
                pivot = pd.crosstab(
                    shot_df["player_id"].astype(str), shot_df["shot_type"],
                )
                pivot.loc["Total"] = pivot.sum()
                pivot["Total"] = pivot.sum(axis=1)
                pivot = pivot.astype(int)
                st.dataframe(pivot)

            # Timeline chart
            st.subheader("Shot Timeline")
            if len(shot_df) > 0:
                color_map = {
                    "Smash": "red", "Lob": "green", "Bandeja/Vibora": "orange",
                    "Volley": "blue", "Drive": "yellow", "Unknown": "gray",
                }
                fig_shots = go.Figure()
                for shot_type_name, color in color_map.items():
                    df_type = shot_df[shot_df["shot_type"] == shot_type_name]
                    if len(df_type) > 0:
                        fig_shots.add_trace(
                            go.Scatter(
                                x=df_type["time"],
                                y=df_type["player_id"],
                                mode="markers",
                                name=shot_type_name,
                                marker=dict(
                                    color=color,
                                    size=df_type["ball_speed_kmh"].clip(5, 30),
                                ),
                                text=df_type["shot_type"],
                                hovertemplate="Player %{y}<br>Time: %{x:.1f}s<br>%{text}<extra></extra>",
                            )
                        )
                fig_shots.update_layout(
                    xaxis_title="Time (s)",
                    yaxis_title="Player ID",
                    yaxis=dict(tickmode="linear", tick0=1, dtick=1),
                    height=300,
                )
                st.plotly_chart(fig_shots, width="stretch")
        else:
            st.info("No shot events detected.")
