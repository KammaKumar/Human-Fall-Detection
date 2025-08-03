import cv2
import time
from fall_core import FallDetectorMulti
import os
import torch

# --- CONFIGURATION ---
# Adjusted thresholds to reduce false positives from normal movements.
FPS = 30
WINDOW_SIZE = 8
V_THRESH = 45.0  # Increased from 30.0 - Requires a more significant vertical speed.
DY_THRESH = 25.0  # Increased from 10.0 - Requires a larger drop.
ASPECT_RATIO_THRESH = 1.4 # Increased from 1.2 - Requires a more distinctly horizontal body shape.

# --- PERFORMANCE SETTINGS ---
# REVERTING to the larger model since the tiny version is unavailable.
# This will be slower but will work with your available files.
MODEL_PATH = "yolov7-w6-pose.pt" 
# Process a larger image size suitable for the w6 model.
INFERENCE_SIZE = 960 

def process_realtime_camera():
    """
    Initializes the fall detector and processes video from the default camera in real-time.
    """
    # --- INITIALIZATION ---
    print("Loading fall detection model...")
    
    # Check for GPU and print a warning if running on CPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == 'cpu':
        print("\nWARNING: You are running on a CPU. Performance will be slow compared to a GPU.")
        print("For best real-time speeds, an NVIDIA GPU with CUDA is recommended.\n")

    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model file not found at '{MODEL_PATH}'")
        print("Please make sure the 'yolov7-w6-pose.pt' file is in this directory.")
        return

    detector = FallDetectorMulti(
        model_path=MODEL_PATH,
        window_size=WINDOW_SIZE,
        fps=FPS,
        v_thresh=V_THRESH,
        dy_thresh=DY_THRESH,
        ar_thresh=ASPECT_RATIO_THRESH,
        inference_size=INFERENCE_SIZE # Pass the new size to the detector
    )
    
    print("Initializing camera...")
    cap = cv2.VideoCapture(0) # Use 0 for the default camera
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return
        
    prev_time = time.time()
    print("Starting real-time detection. Press 'q' to quit.")

    # --- MAIN LOOP ---
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to grab frame.")
            break

        # Process the current frame to detect falls
        _image, prev_time, fall_detected = detector.process_frame(frame, prev_time)

        # If a fall is detected, display a prominent alert on the screen
        if fall_detected:
            print(">>> FALL DETECTED ON FRAME! <<<")
            cv2.putText(
                _image,
                "FALL DETECTED!",
                (20, 70), # Position of the text
                cv2.FONT_HERSHEY_TRIPLEX, # A bolder font for visibility
                1.5, # Font scale
                (0, 0, 255), # Color in BGR (Red)
                2, # Thickness
                cv2.LINE_AA, # Anti-aliased line
            )

        # Display the processed frame
        cv2.imshow("Real-Time Fall Detection", _image)

        # Check for user input to quit the application
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("Exiting...")
            break

    # --- CLEANUP ---
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    process_realtime_camera()
