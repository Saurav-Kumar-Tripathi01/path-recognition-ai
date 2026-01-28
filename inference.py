"""
Live video inference script for path recognition.
Marks walkable paths on live video frames.
"""

import cv2
import numpy as np
import tensorflow as tf
from tf_agents.environments import tf_py_environment
from tf_agents.policies import policy_saver
import argparse
from collections import deque

class PathRecognitionInference:
    def __init__(self, model_dir, frame_height=480, frame_width=640):
        """
        Initialize the path recognition inference engine.
        
        Args:
            model_dir: Path to saved policy model
            frame_height: Height of video frames
            frame_width: Width of video frames
        """
        self.frame_height = frame_height
        self.frame_width = frame_width
        
        # Load the trained policy
        self.policy = policy_saver.PolicySaver.load(model_dir)
        
        # History for smoother predictions
        self.path_history = deque(maxlen=5)
        
    def preprocess_frame(self, frame):
        """
        Preprocess video frame to match model input expectations.
        Divide frame into a 5x5 grid and extract path information.
        """
        # Resize frame to match expected input size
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
        
        observation = np.zeros((5, 5), dtype=np.int32)
        for i in range(5):
            for j in range(5):
                cell = binary[i*cell_height:(i+1)*cell_height, 
                             j*cell_width:(j+1)*cell_width]
                # If cell has significant white pixels, mark as walkable
                observation[i, j] = 1 if np.mean(cell) > 50 else 0
        
        return observation, binary, gray
    
    def predict_action(self, observation):
        """
        Predict the best action (path direction) based on observation.
        Returns: action (0=left, 1=forward, 2=right)
        """
        # Convert observation to tensor
        time_step = tf.nest.map_structure(
            lambda x: tf.constant(np.expand_dims(x, 0), dtype=tf.int32),
            {'observation': observation}
        )
        
        # Get action from policy
        action_step = self.policy.action(time_step)
        action = action_step.action.numpy()[0]
        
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
                
                # Color: green for walkable, red for non-walkable
                color = (0, 255, 0) if observation[i, j] == 1 else (0, 0, 255)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                
                # Add transparency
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
    
    def run_on_video(self, video_source=0, output_path=None):
        """
        Run inference on live video or video file.
        
        Args:
            video_source: 0 for webcam, or path to video file
            output_path: Path to save output video (optional)
        """
        cap = cv2.VideoCapture(video_source)
        
        if not cap.isOpened():
            print("Error: Cannot open video source")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Setup video writer if output path specified
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        print("Starting inference... Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Preprocess frame
            observation, binary_mask, gray = self.preprocess_frame(frame)
            
            # Get prediction
            action = self.predict_action(observation)
            
            # Draw overlays
            output_frame = self.draw_path_overlay(frame, observation, action, binary_mask)
            
            # Display frame
            cv2.imshow('Path Recognition - Live Inference', output_frame)
            
            # Write to output video if specified
            if out:
                out.write(output_frame)
            
            # Check for quit command
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        cap.release()
        if out:
            out.release()
        cv2.destroyAllWindows()
        
        print("Inference complete!")


def main():
    parser = argparse.ArgumentParser(description='Run path recognition on live video')
    parser.add_argument('--model', type=str, default='models/rl_navigation_policy',
                       help='Path to saved policy model')
    parser.add_argument('--video', type=str, default='0',
                       help='Video source (0 for webcam, or path to video file)')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save output video')
    
    args = parser.parse_args()
    
    # Convert video source
    video_source = 0 if args.video == '0' else args.video
    
    # Initialize inference engine
    inference = PathRecognitionInference(args.model)
    
    # Run on video
    inference.run_on_video(video_source=video_source, output_path=args.output)


if __name__ == '__main__':
    main()
