"""
Live video inference script for path recognition from IP camera.
Supports IP cameras accessible via HTTP/RTSP streams.
"""

import cv2
import numpy as np
import tensorflow as tf
import argparse
from collections import deque
import time

class PathRecognitionInference:
    def __init__(self, actor_model_path="models/actor_network.h5", frame_height=480, frame_width=640):
        """
        Initialize the path recognition inference engine.
        
        Args:
            actor_model_path: Path to saved actor network model
            frame_height: Height of video frames
            frame_width: Width of video frames
        """
        self.frame_height = frame_height
        self.frame_width = frame_width
        
        # Load the trained actor network
        self.actor_net = tf.keras.models.load_model(actor_model_path)
        print(f"Loaded model from {actor_model_path}")
        
        # History for smoother predictions
        self.path_history = deque(maxlen=5)
        self.action_history = deque(maxlen=5)
        self.fps_history = deque(maxlen=30)
        
    def preprocess_frame(self, frame):
        """
        Preprocess video frame to match model input expectations.
        Divide frame into a 5x5 grid and extract path information.
        """
        # Resize frame
        frame_resized = cv2.resize(frame, (640, 480))
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection to identify path boundaries
        edges = cv2.Canny(gray, 50, 150)
        
        # Apply morphological operations to enhance path
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        path_mask = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # Thresholding to create binary image
        _, binary = cv2.threshold(path_mask, 127, 255, cv2.THRESH_BINARY)
        
        # Create observation: 5x5 grid representation
        cell_height = binary.shape[0] // 5
        cell_width = binary.shape[1] // 5
        
        observation = np.zeros((5, 5), dtype=np.float32)
        for i in range(5):
            for j in range(5):
                cell = binary[i*cell_height:(i+1)*cell_height, 
                             j*cell_width:(j+1)*cell_width]
                # Normalize to 0-1 range
                observation[i, j] = np.mean(cell) / 255.0
        
        return observation, binary, gray
    
    def predict_action(self, observation):
        """
        Predict the best action (path direction) based on observation.
        Returns: action (0=left, 1=forward, 2=right)
        """
        # Add batch dimension
        observation_batch = np.expand_dims(observation, axis=0).astype(np.float32)
        
        # Get logits from actor network
        logits = self.actor_net(observation_batch, training=False)
        
        # Get action with highest probability
        action = tf.argmax(logits[0]).numpy()
        
        return int(action)
    
    def draw_path_overlay(self, frame, observation, action, binary_mask):
        """
        Draw the recognized path on the frame.
        """
        h, w = frame.shape[:2]
        
        # Create overlay for path visualization
        overlay = frame.copy()
        
        # Draw grid cells with path information
        cell_height = h // 5
        cell_width = w // 5
        
        for i in range(5):
            for j in range(5):
                x1 = j * cell_width
                y1 = i * cell_height
                x2 = x1 + cell_width
                y2 = y1 + cell_height
                
                # Color intensity based on path probability
                intensity = int(observation[i, j] * 255)
                if intensity > 128:
                    color = (0, 255, 0)  # Green for walkable
                else:
                    color = (0, 0, 255)  # Red for non-walkable
                
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        
        # Blend overlay with original frame
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Draw predicted direction based on action
        center_x, center_y = w // 2, h // 2
        arrow_length = 100
        
        if action == 0:  # Left
            cv2.arrowedLine(frame, (center_x, center_y), 
                           (center_x - arrow_length, center_y), 
                           (255, 255, 0), 3, tipLength=0.3)
        elif action == 1:  # Forward
            cv2.arrowedLine(frame, (center_x, center_y), 
                           (center_x, center_y - arrow_length), 
                           (255, 255, 0), 3, tipLength=0.3)
        else:  # Right
            cv2.arrowedLine(frame, (center_x, center_y), 
                           (center_x + arrow_length, center_y), 
                           (255, 255, 0), 3, tipLength=0.3)
        
        # Draw action label
        action_text = ["LEFT", "FORWARD", "RIGHT"][action]
        cv2.putText(frame, f"Direction: {action_text}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        return frame
    
    def run_on_ip_camera(self, camera_url, output_path=None, connection_timeout=10):
        """
        Run inference on IP camera stream.
        
        Args:
            camera_url: URL of IP camera (e.g., http://10.36.141.88:8080/video or rtsp://...)
            output_path: Path to save output video (optional)
            connection_timeout: Timeout for connecting to camera in seconds
        """
        print(f"Connecting to IP camera at {camera_url}...")
        print("This may take a moment depending on network speed...")
        
        cap = cv2.VideoCapture(camera_url)
        
        # Set connection properties
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer for lower latency
        
        # Try to connect
        start_time = time.time()
        connected = False
        
        while time.time() - start_time < connection_timeout:
            ret, frame = cap.read()
            if ret:
                connected = True
                print("✓ Successfully connected to IP camera!")
                break
            time.sleep(0.5)
        
        if not connected:
            print("✗ Error: Could not connect to IP camera")
            print(f"Tried to connect to: {camera_url}")
            print("\nTroubleshooting tips:")
            print("1. Check if the camera URL is correct")
            print("2. Verify the IP address and port are accessible")
            print("3. Try adding /video or /stream to the URL")
            print("4. Some cameras may require authentication")
            print("5. Check your network connection to the camera")
            cap.release()
            return
        
        # Get video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Camera Resolution: {width}x{height}")
        print(f"Camera FPS: {fps}")
        
        # Setup video writer if output path specified
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, 30, (width, height))
            print(f"Recording to: {output_path}")
        
        print("\nStarting inference...")
        print("Press 'q' to quit, 'r' to toggle recording")
        
        frame_count = 0
        recording = False
        last_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Lost connection to camera or end of stream")
                break
            
            frame_count += 1
            current_time = time.time()
            
            # Preprocess frame
            observation, binary_mask, gray = self.preprocess_frame(frame)
            
            # Get prediction
            action = self.predict_action(observation)
            
            # Draw overlays
            output_frame = self.draw_path_overlay(frame, observation, action, binary_mask)
            
            # Calculate FPS
            if current_time - last_time > 0:
                current_fps = 1 / (current_time - last_time)
                self.fps_history.append(current_fps)
                avg_fps = np.mean(list(self.fps_history))
                
                # Draw FPS
                cv2.putText(output_frame, f"FPS: {avg_fps:.1f}", 
                           (width - 150, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            last_time = current_time
            
            # Draw recording indicator
            if recording and out:
                cv2.circle(output_frame, (30, 30), 10, (0, 0, 255), -1)
                cv2.putText(output_frame, "REC", (50, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display frame
            cv2.imshow('Path Recognition - IP Camera Feed', output_frame)
            
            # Write to output video if recording
            if recording and out:
                out.write(output_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                if out is not None:
                    recording = not recording
                    status = "started" if recording else "stopped"
                    print(f"Recording {status}")
        
        # Cleanup
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        print(f"\nInference complete! Processed {frame_count} frames")


def main():
    parser = argparse.ArgumentParser(description='Run path recognition on IP camera feed')
    parser.add_argument('--camera-url', type=str, default='http://10.36.141.88:8080/video',
                       help='IP camera URL (e.g., http://10.36.141.88:8080/video or rtsp://...)')
    parser.add_argument('--actor-model', type=str, default='models/actor_network.h5',
                       help='Path to saved actor network model')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output video')
    
    args = parser.parse_args()
    
    # Initialize inference engine
    try:
        inference = PathRecognitionInference(actor_model_path=args.actor_model)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure to train the model first: python train_simple.py")
        return
    
    # Run on IP camera
    inference.run_on_ip_camera(camera_url=args.camera_url, output_path=args.output)


if __name__ == '__main__':
    main()
