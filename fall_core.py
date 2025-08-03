import cv2
import os
import numpy as np
from collections import deque
from utils.datasets import letterbox
from utils.general import non_max_suppression_kpt
from utils.plots import output_to_keypoint
from torchvision import transforms
import torch
import math
import time
from uuid import uuid4

class PersonFallTracker:
    def __init__(self, window_size, fps, v_thresh, ar_thresh, dy_thresh, fall_cooldown=15):
        self.pose_window = deque(maxlen=window_size)
        self.window_size = window_size
        self.fps = fps
        self.v_thresh = v_thresh
        self.ar_thresh = ar_thresh
        self.dy_thresh = dy_thresh
        
        # State management for fall detection
        self.is_falling = False
        self.fall_cooldown_frames = fall_cooldown
        self.frames_since_fall = 0

    def add_pose(self, pose):
        # Add pose if it's reasonably complete
        if self.is_pose_complete(pose):
            self.pose_window.append(pose)

    def is_ready(self):
        return len(self.pose_window) == self.window_size

    def compute_center_of_mass(self, pose):
        # Use all available keypoints for a more stable center of mass
        points = np.array([[pose[i], pose[i+1]] for i in range(0, len(pose)-2, 3) if pose[i+2] > 0.2])
        if len(points) > 0:
            return np.mean(points, axis=0)
        return np.array([0, 0])

    def compute_velocity(self, p1, p2):
        c1 = self.compute_center_of_mass(p1)
        c2 = self.compute_center_of_mass(p2)
        
        # Avoid false positives if center of mass is not detected
        if np.all(c1 == 0) or np.all(c2 == 0):
            return 0.0, 0.0

        dx, dy = c2[0] - c1[0], c2[1] - c1[1]
        dist = math.sqrt(dx**2 + dy**2)
        t = (self.window_size - 1) / self.fps if self.fps > 0 else float('inf')
        return min(dist / t, 300.0) if t > 0 else 0.0, dy

    def _safe_aspect_ratio(self, p):
        length = len(p) - (len(p) % 3)
        x = [p[i] for i in range(0, length, 3) if p[i+2] > 0.2]
        y = [p[i + 1] for i in range(0, length, 3) if p[i+2] > 0.2]
        if not x or not y:
            return 0
        w, h = max(x) - min(x), max(y) - min(y)
        return w / h if h else 0

    def compute_ar_delta(self, p1, p2):
        return self._safe_aspect_ratio(p2) - self._safe_aspect_ratio(p1)

    def check_fall(self):
        if self.is_falling:
            self.frames_since_fall += 1
            if self.frames_since_fall < self.fall_cooldown_frames:
                # Keep fall state active during cooldown
                cx, cy, w, h = self.pose_window[-1][2], self.pose_window[-1][3], self.pose_window[-1][4], self.pose_window[-1][5]
                return True, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), "FALL COOLDOWN", "Fall"
            else:
                # Reset after cooldown
                self.is_falling = False
                self.frames_since_fall = 0

        if not self.is_ready():
            return False, None, None, ""

        p1, p2 = self.pose_window[0], self.pose_window[-1]
        v, dy = self.compute_velocity(p1, p2)
        ar_delta = self.compute_ar_delta(p1, p2)
        ar_end = self._safe_aspect_ratio(p2)
        
        debug = (
            f"v={v:.1f}/{self.v_thresh:.1f}, "
            f"dy={dy:.1f}/{self.dy_thresh:.1f}, "
            f"ar_d={ar_delta:.2f}/{self.ar_thresh:.2f}"
        )

        tag = []
        # Condition 1: High velocity drop
        if v > self.v_thresh and dy > self.dy_thresh:
            tag.append("SpeedDrop")
        # Condition 2: Change in aspect ratio (person becomes horizontal)
        if ar_end > self.ar_thresh and dy > self.dy_thresh:
            tag.append("BodyRotate")

        if tag:
            self.is_falling = True
            self.frames_since_fall = 0
            cx, cy, w, h = p2[2], p2[3], p2[4], p2[5]
            bbox = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)
            return True, bbox, debug, " ".join(tag)

        return False, None, debug, ""

    def is_pose_complete(self, pose):
        # Relax the completion criteria: require at least 6 visible joints
        try:
            visible_joints = 0
            length = len(pose) - (len(pose) % 3)
            for i in range(0, length, 3):
                if pose[i + 2] > 0.2: # Check confidence score
                    visible_joints += 1
            return visible_joints >= 6
        except IndexError:
            return False

class FallDetectorMulti:
    def __init__(
        self,
        model_path="yolov7-w6-pose.pt",
        window_size=10,
        fps=30,
        v_thresh=60.0,
        ar_thresh=0.35,
        dy_thresh=20.0,
        inference_size=960 # ADDED parameter with default
    ):
        self.model, self.device = self.load_model(model_path)
        self.trackers = {}
        self.window_size = window_size
        self.fps = fps
        self.v_thresh = v_thresh
        self.ar_thresh = ar_thresh
        self.dy_thresh = dy_thresh
        self.next_id = 1
        self.inference_size = inference_size # STORE parameter

    def draw_debug_overlay(self, image, results):
        for tid, pose, tag, debug, bbox, v, dy, ar in results:
            if bbox:
                cx, cy = int(bbox[0]), int(bbox[1] - 10)
            else:
                cx, cy = int(pose[2]), int(pose[3])

            cv2.putText(
                image,
                f"ID: {tid}",
                (cx, cy - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )
            if debug:
                 cv2.putText(
                    image,
                    debug,
                    (cx, cy + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (100, 255, 100),
                    1,
                )
        return image

    def load_model(self, path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        weights = torch.load(path, map_location=device, weights_only=False)
        model = weights["model"].float().eval()
        return (model.half().to(device) if torch.cuda.is_available() else model), device

    def get_pose(self, image):
        # USE the parameter here
        image = letterbox(image, self.inference_size, stride=64, auto=True)[0]
        tensor = transforms.ToTensor()(image).unsqueeze(0)
        if torch.cuda.is_available():
            tensor = tensor.half().to(self.device)
        with torch.no_grad():
            output, _ = self.model(tensor)
        output = non_max_suppression_kpt(
            output,
            0.25,
            0.65,
            nc=self.model.yaml["nc"],
            nkpt=self.model.yaml["nkpt"],
            kpt_label=True,
        )
        return output_to_keypoint(output), image[:, :, ::-1]

    def match_pose_to_tracker(
        self,
        pose,
        trackers,
        assigned_ids,
        dist_thresh=100, 
        height_thresh=80, 
        timeout=2.0, 
    ):
        import time

        def center_and_height(p):
            keypoints = np.array([[p[i], p[i+1]] for i in range(0, len(p)-2, 3) if p[i+2] > 0.2])
            if len(keypoints) == 0:
                return (0, 0), 0
            x_vals, y_vals = keypoints[:, 0], keypoints[:, 1]
            center = (np.mean(x_vals), np.mean(y_vals))
            height = np.max(y_vals) - np.min(y_vals) if len(y_vals) > 1 else 0
            return center, height

        c_pose, h_pose = center_and_height(pose)
        if h_pose == 0: return None

        best_tid = None
        best_dist = float("inf")
        now = time.time()

        for tid, tracker in trackers.items():
            if tid in assigned_ids:
                continue
            if not tracker.pose_window:
                continue
            if hasattr(tracker, "last_update") and now - tracker.last_update > timeout:
                continue

            c_track, h_track = center_and_height(tracker.pose_window[-1])
            dist = np.linalg.norm(np.array(c_pose) - np.array(c_track))
            h_diff = abs(h_pose - h_track)

            if dist < dist_thresh and h_diff < height_thresh:
                if dist < best_dist:
                    best_tid = tid
                    best_dist = dist
        
        if best_tid:
            assigned_ids.add(best_tid)
        return best_tid


    def draw_fps(self, frame, prev_time):
        import time
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time) if (curr_time - prev_time) > 0 else 0
        cv2.putText(
            frame,
            f"FPS: {fps:.2f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        return frame, curr_time

    def process_frame(self, frame, prev_time=None, writer=None):
        people, processed_frame = self.get_pose(frame)
        _image = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)
        assigned_ids = set()
        results = []
        fall_detected_this_frame = False

        for pose in people:
            tid = self.match_pose_to_tracker(pose, self.trackers, assigned_ids)
            if tid is None:
                tid = str(self.next_id)
                self.next_id += 1
                self.trackers[tid] = PersonFallTracker(
                    self.window_size,
                    self.fps,
                    self.v_thresh,
                    self.ar_thresh,
                    self.dy_thresh,
                )
            self.trackers[tid].add_pose(pose)
            self.trackers[tid].last_update = time.time()

            is_fall, bbox, debug, tag = self.trackers[tid].check_fall()
            v, dy, ar_delta = (None, None, None)

            if self.trackers[tid].is_ready():
                 p1, p2 = self.trackers[tid].pose_window[0], self.trackers[tid].pose_window[-1]
                 v, dy = self.trackers[tid].compute_velocity(p1, p2)
                 ar_delta = self.trackers[tid].compute_ar_delta(p1, p2)


            if is_fall and bbox:
                fall_detected_this_frame = True
                x1, y1, x2, y2 = map(int, bbox)
                cv2.rectangle(_image, (x1, y1), (x2, y2), (255, 0, 0), 4)
                cv2.putText(
                    _image, tag.upper(), (x1, y1 - 10), 0, 0.8, (0, 0, 255), 2
                )
            
            results.append((tid, pose, tag, debug, bbox, v, dy, ar_delta))

        # Clean up old trackers
        now = time.time()
        for tid in list(self.trackers.keys()):
            if now - self.trackers[tid].last_update > 5.0: # 5 second timeout
                del self.trackers[tid]

        _image = self.draw_debug_overlay(_image, results)

        if prev_time is not None:
            _image, new_time = self.draw_fps(_image, prev_time)
            if writer:
                writer.write(_image)
            return _image, new_time, fall_detected_this_frame
        else:
            if writer:
                writer.write(_image)
            return _image, fall_detected_this_frame
