import time
import cv2
import pandas as pd
import streamlit as st
from ai_agent import generate_teaching_suggestions
from vision_engine import ClassroomVisionTracker

st.set_page_config(
    page_title="Multimodal Attendance & Engagement Agent", layout="wide"
)
st.title("Multimodal Attendance & Engagement Agent")

if "tracker" not in st.session_state:
    st.session_state.tracker = ClassroomVisionTracker()
if "logs" not in st.session_state:
    st.session_state.logs = []
if "ai_advice" not in st.session_state:
    st.session_state.ai_advice = (
        "Run the camera for a few seconds and click Generate AI Teaching Suggestions."
    )

with st.sidebar:
    topic = st.text_input("Lecture Topic", value="Introduction to Neural Networks")
    run_camera = st.toggle("Start Camera", value=False)
    audio_level = st.slider("Audio Activity (0 - 100)", 0, 100, 35)
    if st.button("Reset Logs", use_container_width=True):
        st.session_state.tracker = ClassroomVisionTracker()
        st.session_state.logs = []
        st.rerun()

col1, col2 = st.columns([1.2, 1])

with col1:
    frame_placeholder = st.empty()
    if run_camera:
        cap = cv2.VideoCapture(0)
        for _ in range(50):
            ret, frame = cap.read()
            if not ret:
                st.error("Unable to access webcam.")
                break
            processed_frame, metrics = st.session_state.tracker.process_frame(
                frame, audio_level
            )
            st.session_state.logs.append(metrics)
            rgb_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)
            time.sleep(0.1)
        cap.release()
        st.rerun()
    else:
        frame_placeholder.info("Toggle Start Camera in the sidebar to begin.")

with col2:
    if st.session_state.logs:
        df = pd.DataFrame(st.session_state.logs)
        latest = df.iloc[-1]
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Attendance",
            "Marked" if latest["attendance_marked"] else "Verifying",
            latest["attendance_time"],
        )
        m2.metric("Engagement Score", f"{latest['engagement_score']}%")
        m3.metric("Faces Detected", latest["faces_detected"])
        st.line_chart(df[["engagement_score"]], height=200)
        st.download_button(
            "Download Session Log (CSV)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="classroom_session_log.csv",
            mime="text/csv",
        )
    else:
        st.write("No session data recorded yet.")

st.divider()
if st.button("Generate AI Teaching Suggestions", type="primary"):
    if len(st.session_state.logs) < 5:
        st.warning("Capture at least a few seconds of camera data first.")
    else:
        df = pd.DataFrame(st.session_state.logs)
        avg_eng = round(df["engagement_score"].mean(), 1)
        latest_eng = df.iloc[-1]["engagement_score"]
        trend = (
            "Dropping"
            if latest_eng < avg_eng - 10
            else ("Rising" if latest_eng > avg_eng + 10 else "Stable")
        )
        summary = {
            "topic": topic,
            "attendance_status": (
                "Verified Present" if df.iloc[-1]["attendance_marked"] else "Unverified"
            ),
            "attendance_time": df.iloc[-1]["attendance_time"],
            "avg_engagement": avg_eng,
            "latest_engagement": latest_eng,
            "avg_movement": round(df["movement_score"].mean(), 2),
            "audio_level": audio_level,
            "trend": trend,
        }
        with st.spinner("Analyzing session data..."):
            st.session_state.ai_advice = generate_teaching_suggestions(summary)

st.info(st.session_state.ai_advice)
