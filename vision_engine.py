import os
import time
import cv2
import numpy as np


class ClassroomVisionTracker:
    def __init__(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        cascade_candidates = [
            os.path.join(base_dir, "haarcascade_frontalface_default.xml"),
        ]
        if hasattr(cv2, "data") and hasattr(cv2.data, "haarcascades"):
            cascade_candidates.append(
                os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            )

        cv2_dir = os.path.dirname(cv2.__file__)
        cascade_candidates.extend([
            os.path.join(cv2_dir, "data", "haarcascade_frontalface_default.xml"),
            os.path.join(cv2_dir, "etc", "haarcascades", "haarcascade_frontalface_default.xml"),
        ])

        cascade_path = next((p for p in cascade_candidates if os.path.exists(p)), None)
        if not cascade_path:
            raise FileNotFoundError(
                "Could not find haarcascade_frontalface_default.xml. Place it in the project folder or reinstall opencv-python."
            )

        self.face_cascade = cv2.CascadeClassifier(cascade_path)
        if self.face_cascade.empty():
            raise RuntimeError(f"Failed to load Haar cascade from: {cascade_path}")

        self.sustained_frames = 0
        self.attendance_marked = False
        self.attendance_timestamp = None
        self.prev_gray = None

    def process_frame(self, frame, audio_level):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
        )
        face_count = len(faces)

        if face_count > 0:
            self.sustained_frames += 1
            if self.sustained_frames >= 15 and not self.attendance_marked:
                self.attendance_marked = True
                self.attendance_timestamp = time.strftime("%H:%M:%S")
        else:
            self.sustained_frames = max(0, self.sustained_frames - 1)

        movement_score = 0.0
        if self.prev_gray is not None:
            diff = cv2.absdiff(self.prev_gray, gray)
            movement_score = float(np.mean(diff))
        self.prev_gray = gray

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(
                frame,
                "Attentive / Facing Front",
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        presence_pts = 50 if face_count > 0 else 0
        movement_pts = (
            25
            if 1.5 <= movement_score <= 18.0
            else (10 if movement_score > 0.5 else 0)
        )
        audio_pts = min(25, int(audio_level * 0.25))
        engagement_score = min(100, presence_pts + movement_pts + audio_pts)

        return frame, {
            "timestamp": time.strftime("%H:%M:%S"),
            "faces_detected": face_count,
            "attendance_marked": self.attendance_marked,
            "attendance_time": self.attendance_timestamp or "Pending...",
            "movement_score": round(movement_score, 2),
            "audio_activity": audio_level,
            "engagement_score": engagement_score,
        }
