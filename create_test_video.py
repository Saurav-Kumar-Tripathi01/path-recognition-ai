"""
Create a synthetic test video for path recognition testing.
Use this to verify the complete pipeline works in Codespace.
"""

import numpy as np
import math

def create_test_video_numpy(filename='test_path_video.mp4', duration_seconds=10, fps=30):
    """
    Create a synthetic video with a simulated walkable path using numpy and imageio.
    
    Args:
        filename: Output video filename
        duration_seconds: Duration of the video
        fps: Frames per second
    """
    try:
        import imageio
    except ImportError:
        print("Installing imageio...")
        import subprocess
        subprocess.check_call([__import__('sys').executable, '-m', 'pip', 'install', 'imageio'])
        import imageio
    
    print(f"Creating synthetic test video: {filename}")
    print(f"Duration: {duration_seconds}s, FPS: {fps}")
    
    frame_count = int(duration_seconds * fps)
    width, height = 640, 480
    
    print(f"Writing {frame_count} frames...")
    
    frames = []
    for frame_num in range(frame_count):
        # Dark gray background (BGR format for consistency)
        frame = np.ones((height, width, 3), dtype=np.uint8) * 40
        
        # Create wavy path (moving from bottom to top)
        path_width = 150
        
        for y in range(height):
            # Create horizontal sine wave
            offset = int(100 * math.sin((y + frame_num * 2) / 50))
            center_x = width // 2 + offset
            
            # Draw path (greenish color - BGR format so green is [0, 200, 100])
            x_start = max(0, center_x - path_width // 2)
            x_end = min(width, center_x + path_width // 2)
            
            frame[y, x_start:x_end] = [0, 200, 100]
        
        # Add some noise/texture to make it more realistic
        noise = np.random.normal(0, 5, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        frames.append(frame)
        
        # Progress indicator
        if (frame_num + 1) % max(1, frame_count // 10) == 0:
            percent = (frame_num + 1) / frame_count * 100
            print(f"  {percent:.0f}% complete...")
    
    # Write video using imageio
    imageio.mimwrite(filename, frames, fps=fps, codec='libx264')
    
    print(f"✓ Test video created successfully!")
    print(f"  File: {filename}")
    print(f"  Resolution: {width}x{height}")
    print(f"  Duration: {duration_seconds} seconds")
    print(f"  Frames: {frame_count}")
    
    return True

def create_test_video(filename='test_path_video.mp4', duration_seconds=10, fps=30):
    """Wrapper for creating test video."""
    return create_test_video_numpy(filename, duration_seconds, fps)

if __name__ == '__main__':
    # Create test video
    create_test_video('test_path_video.mp4', duration_seconds=10, fps=30)
    
    print("\n" + "=" * 70)
    print("NEXT STEPS")
    print("=" * 70)
    print("\nRun inference on the test video:")
    print("  python inference_simple.py --video test_path_video.mp4")
    print("\nOr with output recording:")
    print("  python inference_simple.py --video test_path_video.mp4 --output output.mp4")
    print("=" * 70)
