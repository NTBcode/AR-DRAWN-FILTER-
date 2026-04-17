
import cv2
import numpy as np
from collections import deque
import time
import math
import sys
import os
import urllib.request

import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ═══════════════════════════════════════════════════════════════════════════════
# TẢI MODEL AI TỰ ĐỘNG (DÀNH CHO TASKS API)
# ═══════════════════════════════════════════════════════════════════════════════
FACE_MODEL_PATH = "face_landmarker.task"
HAND_MODEL_PATH = "hand_landmarker.task"

def download_models_if_needed():
    models = {
        FACE_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        HAND_MODEL_PATH: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    }
    
    for filename, url in models.items():
        if not os.path.exists(filename):
            print(f"[*] Đang tải mô hình AI: {filename}...")
            urllib.request.urlretrieve(url, filename)
            print(f"[+] Đã tải xong: {filename}\n")

download_models_if_needed()

try:
    FACEMESH_TESSELATION = mp.solutions.face_mesh.FACEMESH_TESSELATION
except AttributeError:
    FACEMESH_TESSELATION = []

HAND_CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), 
                    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), 
                    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

# ═══════════════════════════════════════════════════════════════════════════════
# PHẦN 1: BẢN ĐỒ CÁC ĐIỂM ĐA GIÁC (POLYGONS) CỦA IRON MAN
# ═══════════════════════════════════════════════════════════════════════════════

# 1. Viền ngoài cùng (Dùng làm mũ bảo hiểm màu ĐỎ)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109
]

# 2. Vùng trung tâm (Dùng làm mặt nạ màu VÀNG) - Đã được chọn lọc cẩn thận để tạo thành vòng khép kín
GOLD_PLATE_INDICES = [
    103, 67, 109, 10, 338, 297, 332,               # Viền trán trên
    298, 333, 334, 293, 300, 368, 353, 345, 372, 367, 365, # Viền má phải
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, # Viền cằm dưới
    138, 143, 116, 124, 139, 70, 63, 105, 66, 107  # Viền má trái nối lại trán
]

LEFT_EYE_INDICES  = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_INDICES = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS_OUTER_INDICES = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

# Bảng màu (BGR)
COLOR_RED_HELMET = (30, 30, 180)   # Đỏ đậm
COLOR_GOLD_PLATE = (50, 200, 250)  # Vàng
COLOR_EYE_GLOW   = (255, 230, 100) # Xanh dương nhạt (phát sáng)
COLOR_EYE_CORE   = (255, 255, 255) # Trắng lõi mắt
COLOR_MOUTH      = (30, 30, 30)    # Đen xám

# ═══════════════════════════════════════════════════════════════════════════════
# PHẦN 2: CLASS NHẬN DIỆN CỬ CHỈ VUỐT TAY
# ═══════════════════════════════════════════════════════════════════════════════

class SwipeGestureDetector:
    def __init__(self):
        self.y_history = deque(maxlen=15)
        self.last_trigger_time = 0.0

    def update(self, wrist_y_normalized: float | None, frame_height: int) -> bool:
        if wrist_y_normalized is None: return False

        self.y_history.append(wrist_y_normalized)
        if len(self.y_history) < 5: return False

        current_time = time.time()
        if current_time - self.last_trigger_time < 1.5: return False

        y_start, y_end = self.y_history[0], self.y_history[-1]
        if (y_end - y_start) * frame_height > 50:
            if sum(1 for i in range(1, len(self.y_history)) if self.y_history[i] > self.y_history[i-1]) >= len(self.y_history) * 0.4:
                self.last_trigger_time = current_time
                self.y_history.clear()
                return True
        return False

# ═══════════════════════════════════════════════════════════════════════════════
# PHẦN 3: CLASS VẼ IRON MAN BẰNG CODE (LOW-POLY DRAWING)
# ═══════════════════════════════════════════════════════════════════════════════

class DrawnIronManFilter:
    def __init__(self, frame_width: int, frame_height: int):
        self.w = frame_width
        self.h = frame_height

    def _get_points_dict(self, face_landmarks_list):
        """Chuyển tọa độ Normalized thành Pixel"""
        return {idx: (int(lm.x * self.w), int(lm.y * self.h)) for idx, lm in enumerate(face_landmarks_list)}

    def _scale_polygon(self, indices, pts_dict, center, scale):
        """Phóng to/thu nhỏ một đa giác từ tâm (Để tạo độ sâu cho mũ bảo hiểm)"""
        poly = []
        cx, cy = center
        for i in indices:
            if i in pts_dict:
                x, y = pts_dict[i]
                nx = int(cx + (x - cx) * scale)
                ny = int(cy + (y - cy) * scale)
                poly.append((nx, ny))
        return np.array(poly, dtype=np.int32).reshape((-1, 1, 2))

    def draw(self, frame: np.ndarray, face_landmarks_list) -> np.ndarray:
        if not face_landmarks_list: return frame
        
        pts = self._get_points_dict(face_landmarks_list)
        overlay = frame.copy()
        
        # Tâm khuôn mặt (Dùng điểm chóp mũi làm mốc phóng to/thu nhỏ)
        center_nose = pts[1]

        # 1. VẼ MŨ BẢO HIỂM ĐỎ (Lớp dưới cùng)
        # Lấy viền khuôn mặt, phóng to ra 15% (Scale 1.15) để ôm trọn đầu
        red_helmet_poly = self._scale_polygon(FACE_OVAL_INDICES, pts, center_nose, 1.15)
        cv2.fillPoly(overlay, [red_helmet_poly], COLOR_RED_HELMET)
        cv2.polylines(overlay, [red_helmet_poly], True, (20, 20, 100), 3, cv2.LINE_AA) # Viền tối

        # 2. VẼ MẶT NẠ VÀNG (Lớp thứ hai)
        # Lấy vòng đa giác trung tâm khuôn mặt, giữ nguyên tỉ lệ (Scale 1.0)
        gold_plate_poly = self._scale_polygon(GOLD_PLATE_INDICES, pts, center_nose, 1.0)
        cv2.fillPoly(overlay, [gold_plate_poly], COLOR_GOLD_PLATE)
        cv2.polylines(overlay, [gold_plate_poly], True, (20, 20, 20), 4, cv2.LINE_AA) # Viền đen phân tách giáp

        # 3. VẼ KHE MẮT PHÁT SÁNG
        for eye_indices in [LEFT_EYE_INDICES, RIGHT_EYE_INDICES]:
            eye_poly = self._scale_polygon(eye_indices, pts, center_nose, 1.0)
            cv2.fillPoly(overlay, [eye_poly], COLOR_EYE_CORE)
            # Vẽ 2 lớp viền tạo hiệu ứng Glow (Phát sáng)
            cv2.polylines(overlay, [eye_poly], True, COLOR_EYE_GLOW, 6, cv2.LINE_AA)
            cv2.polylines(overlay, [eye_poly], True, (255, 255, 255), 2, cv2.LINE_AA)

        # 4. VẼ KHE MIỆNG (Mouth Slit)
        mouth_poly = self._scale_polygon(LIPS_OUTER_INDICES, pts, center_nose, 1.0)
        cv2.fillPoly(overlay, [mouth_poly], COLOR_MOUTH)
        cv2.polylines(overlay, [mouth_poly], True, (10, 10, 10), 2, cv2.LINE_AA)

        # 5. VẼ LƯỚI CHI TIẾT (Tesselation Texture)
        # Bí quyết để nhìn nó giống mặt nạ 3D ghép từ các mảnh sắt: 
        # Vẽ toàn bộ lưới tam giác bằng màu đen mờ (Opacity thấp)
        for connection in FACEMESH_TESSELATION:
            idx1, idx2 = connection[0], connection[1]
            if idx1 in pts and idx2 in pts:
                # Vẽ line đen mỏng
                cv2.line(overlay, pts[idx1], pts[idx2], (0, 0, 0), 1, cv2.LINE_AA)

        # 6. HÒA TRỘN (Alpha Blending)
        # Trộn lớp mặt nạ (overlay) với camera thật ở mức 85% để nhìn mượt mà và chân thực
        return cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)

# ═══════════════════════════════════════════════════════════════════════════════
# PHẦN 4: HUD & INDICATORS
# ═══════════════════════════════════════════════════════════════════════════════

def draw_raw_hand_landmarks(frame, hand_landmarks_list, w, h):
    if not hand_landmarks_list: return frame
    for conn in HAND_CONNECTIONS:
        pt1 = (int(hand_landmarks_list[conn[0]].x * w), int(hand_landmarks_list[conn[0]].y * h))
        pt2 = (int(hand_landmarks_list[conn[1]].x * w), int(hand_landmarks_list[conn[1]].y * h))
        cv2.line(frame, pt1, pt2, (255, 255, 255), 2, cv2.LINE_AA)
    for lm in hand_landmarks_list:
        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 4, (0, 0, 255), -1, cv2.LINE_AA)
    return frame

def draw_raw_face_landmarks(frame, face_landmarks_list, w, h):
    if not face_landmarks_list: return frame
    overlay = frame.copy()
    for connection in FACEMESH_TESSELATION:
        idx1, idx2 = connection[0], connection[1]
        if idx1 < len(face_landmarks_list) and idx2 < len(face_landmarks_list):
            pt1 = (int(face_landmarks_list[idx1].x * w), int(face_landmarks_list[idx1].y * h))
            pt2 = (int(face_landmarks_list[idx2].x * w), int(face_landmarks_list[idx2].y * h))
            cv2.line(overlay, pt1, pt2, (150, 150, 150), 1, cv2.LINE_AA)
    for lm in face_landmarks_list:
        cv2.circle(overlay, (int(lm.x * w), int(lm.y * h)), 2, (0, 255, 0), -1, cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

def draw_hud(frame, filter_active, fps):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 50), (0, 0, 0), -1)
    status_text  = "MODE: DRAWN IRON MAN MASK" if filter_active else "MODE: RAW FACE MESH"
    status_color = (50, 200, 250) if filter_active else (50, 255, 50)
    cv2.putText(frame, status_text, (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 130, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(frame, "Swipe DOWN -> Toggle Mask | 'Q' -> Quit", (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 140), 1, cv2.LINE_AA)
    cv2.line(frame, (0, 50), (w, 50), (0, 180, 120), 1)
    return frame

def draw_swipe_indicator(frame, wrist_y_px, y_history):
    if wrist_y_px is None or len(y_history) < 2: return frame
    h, bar_x, bar_y1, bar_y2 = frame.shape[0], frame.shape[1] - 30, 80, frame.shape[0] - 80
    bar_h = bar_y2 - bar_y1
    cv2.rectangle(frame, (bar_x - 8, bar_y1), (bar_x + 8, bar_y2), (30, 30, 30), -1)
    dot_y = int(bar_y1 + min(max(y_history[-1], 0.0), 1.0) * bar_h)
    cv2.circle(frame, (bar_x, dot_y), 8, (0, 80, 50), -1)
    cv2.circle(frame, (bar_x, dot_y), 5, (0, 255, 150), -1)
    return frame

# ═══════════════════════════════════════════════════════════════════════════════
# PHẦN 5: VÒNG LẶP CHÍNH
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  AR DRAWN IRON MAN FILTER (Low-Poly Rendering)")
    print("=" * 60)

    face_landmarker = vision.FaceLandmarker.create_from_options(
        vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=FACE_MODEL_PATH), running_mode=vision.RunningMode.VIDEO))
    hand_landmarker = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=HAND_MODEL_PATH), running_mode=vision.RunningMode.VIDEO))

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    actual_w, actual_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    gesture_detector = SwipeGestureDetector()
    drawn_filter     = DrawnIronManFilter(actual_w, actual_h)

    filter_active = False
    fps_counter, fps_timer, current_fps = 0, time.time(), 0.0
    last_timestamp_ms = 0

    while True:
        ret, frame = cap.read()
        if not ret: break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        current_timestamp_ms = max(int(time.time() * 1000), last_timestamp_ms + 1)
        last_timestamp_ms = current_timestamp_ms

        face_result = face_landmarker.detect_for_video(mp_image, current_timestamp_ms)
        hand_result = hand_landmarker.detect_for_video(mp_image, current_timestamp_ms)

        hand_landmarks_list = hand_result.hand_landmarks[0] if hand_result.hand_landmarks else None
        face_landmarks_list = face_result.face_landmarks[0] if face_result.face_landmarks else None
        
        wrist_y = hand_landmarks_list[0].y if hand_landmarks_list else None

        if gesture_detector.update(wrist_y, actual_h):
            filter_active = not filter_active

        if hand_landmarks_list:
            frame = draw_raw_hand_landmarks(frame, hand_landmarks_list, actual_w, actual_h)

        if face_landmarks_list:
            if filter_active:
                frame = drawn_filter.draw(frame, face_landmarks_list)
            else:
                frame = draw_raw_face_landmarks(frame, face_landmarks_list, actual_w, actual_h)

        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            current_fps, fps_counter, fps_timer = fps_counter / (time.time() - fps_timer), 0, time.time()

        frame = draw_hud(frame, filter_active, current_fps)
        if hand_landmarks_list:
            frame = draw_swipe_indicator(frame, int(wrist_y * actual_h), gesture_detector.y_history)

        cv2.imshow("AR Drawn Iron Man", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), ord('Q'), 27): break

    face_landmarker.close()
    hand_landmarker.close()
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()