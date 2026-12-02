"""
IRIS HUD on a live webcam: face ID, emotion and live subtitles (gaze is video-mode only, too slow on CPU).

    python -m src.hud_live [--camera 0]

Press 'q' in the window to quit.
"""

import argparse
import queue
import threading
from collections import deque

import cv2
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from fer import FER
from ultralytics import YOLO

from src import config
from src.faceid.recognizer import face_recognition

# ================= CONFIG =================
MODEL_SIZE = "tiny"
DEVICE = "cpu"
SAMPLE_RATE = 16000
CHUNK_DURATION = 3.0  # seconds

# Emotion colors
emotion_colors = {
    'angry': (0, 0, 255),
    'disgust': (0, 128, 0),
    'fear': (128, 0, 128),
    'happy': (0, 255, 255),
    'sad': (255, 0, 0),
    'surprise': (255, 165, 0),
    'neutral': (200, 200, 200)
}


def draw_multiline_text(frame, text, x, y, font, font_scale, color, thickness, max_width):
    """Draw text on frame and wrap lines that exceed max_width."""
    words = text.split()
    line = ""
    y_offset = 0

    for word in words:
        # Test line width
        test_line = f"{line} {word}".strip()
        (w, h), _ = cv2.getTextSize(test_line, font, font_scale, thickness)
        if w > max_width:
            # Draw current line
            cv2.putText(frame, line, (x, y + y_offset), font, font_scale, color, thickness)
            line = word
            y_offset += h + 5  # move to next line
        else:
            line = test_line

    # Draw the last line
    if line:
        cv2.putText(frame, line, (x, y + y_offset), font, font_scale, color, thickness)


# ================= AUDIO RECORDING THREAD =================
def record_audio(audio_queue):
    while True:
        audio = sd.rec(
            int(CHUNK_DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )
        sd.wait()
        audio_queue.put(audio[:, 0].copy())


# ================= TRANSCRIPTION THREAD =================
def transcribe_loop(whisper_model, audio_queue, text_queue):
    buffer = deque(maxlen=int(SAMPLE_RATE * 3))  # rolling 3s buffer

    while True:
        chunk = audio_queue.get()
        buffer.extend(chunk)

        audio_np = np.array(buffer, dtype=np.float32)

        segments, _ = whisper_model.transcribe(
            audio_np,
            beam_size=1,
            language="en"
        )

        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
        if text:
            text_queue.put(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0, help="webcam index (try 1/2 with several cameras)")
    args = parser.parse_args()

    if not config.FACE_DET_MODEL.exists():
        parser.error(f"missing model weights: {config.FACE_DET_MODEL} (see models/README.md)")

    # ================= LOAD MODELS =================
    print("[INFO] Loading models...")
    whisper_model = WhisperModel(
        MODEL_SIZE,
        device=DEVICE,
        compute_type="int8"
    )
    yolo_model = YOLO(str(config.FACE_DET_MODEL))
    emotion_detector = FER(mtcnn=True)
    print("[INFO] Models loaded.")

    # ================= QUEUES + THREADS =================
    audio_queue = queue.Queue()
    text_queue = queue.Queue()
    threading.Thread(target=record_audio, args=(audio_queue,), daemon=True).start()
    threading.Thread(target=transcribe_loop, args=(whisper_model, audio_queue, text_queue), daemon=True).start()

    # ================= WEBCAM LOOP =================
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"[ERROR] Cannot open webcam {args.camera}")
    latest_text = ""

    print("[INFO] Starting webcam... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # -------- Update transcription --------
        while not text_queue.empty():
            latest_text = text_queue.get()

        # -------- Face detection (YOLO) --------
        results = yolo_model(frame, verbose=False)[0]

        faces = []
        if results.boxes is not None:
            faces = results.boxes.xyxy.cpu().numpy()

        # -------- Emotion detection --------
        dominant_emotions = []
        for (xmin, ymin, xmax, ymax) in faces:
            xmin, ymin, xmax, ymax = map(int, [xmin, ymin, xmax, ymax])
            h, w = frame.shape[:2]

            # Add padding
            dx = int(0.1 * (xmax - xmin))
            dy = int(0.1 * (ymax - ymin))
            xmin_pad = max(0, xmin - dx)
            ymin_pad = max(0, ymin - dy)
            xmax_pad = min(w, xmax + dx)
            ymax_pad = min(h, ymax + dy)

            face_img = frame[ymin_pad:ymax_pad, xmin_pad:xmax_pad]

            dominant_emotion = "Neutral"
            try:
                emotions = emotion_detector.detect_emotions(face_img)  # FER expects BGR
                if emotions:
                    dominant_emotion = max(emotions[0]["emotions"], key=emotions[0]["emotions"].get)
            except Exception as e:
                print("FER error:", e)

            dominant_emotions.append(dominant_emotion)

        # --------- Face Recognition -----------
        face_recognitions = []
        for (xmin, ymin, xmax, ymax) in faces:
            xmin, ymin, xmax, ymax = map(int, [xmin, ymin, xmax, ymax])
            face_img = frame[ymin:ymax, xmin:xmax]
            detected = face_recognition(face_img)
            face_recognitions.append(detected["pred"] if detected else None)

        # -------- Draw faces + emotions --------
        for (bbox, dom_em, identity) in zip(faces, dominant_emotions, face_recognitions):
            xmin, ymin, xmax, ymax = map(int, bbox)  # ensure integers

            # Ensure dom_em is string
            dom_em_str = str(dom_em).upper() if dom_em is not None else "NEUTRAL"

            color = emotion_colors.get(dom_em_str.lower(), (255, 255, 255))

            # Draw emotion
            cv2.putText(frame, dom_em_str, (xmin, max(15, ymin-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Draw recognized identity (above the emotion)
            if identity is not None:
                cv2.putText(frame, str(identity), (xmin, max(15, ymin-25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # -------- Overlay transcription --------
        max_width = frame.shape[1] - 20  # leave 10px margin
        draw_multiline_text(frame, latest_text, 10, 30, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2, max_width)

        cv2.imshow("IRIS HUD - live", frame)

        # ===== WaitKey is required to refresh the window =====
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # ================= CLEANUP =================
    cap.release()
    cv2.destroyAllWindows()
    print("[INFO] Shutdown complete.")


if __name__ == "__main__":
    main()
