# Path Recognition AI - Setup & Usage Guide

## Overview

This project implements a reinforcement learning agent that learns to recognize and follow walkable paths, similar to driverless car path recognition systems. The agent uses an Actor-Critic policy gradient approach (simplified PPO).

## Fixed Issues

### Previous Problems
1. **Module Import Error**: `from custom_env import WalkablePathEnv` failed due to filename containing a dash
   - **Solution**: Used `importlib.util` to handle the dash in `custom-env.py`

2. **Missing tf-agents Installation**: Dependencies were complex and had build issues with pygame
   - **Solution**: Created simplified versions using pure Keras/TensorFlow without tf-agents

3. **Environment Class Issues**: Environment methods were nested inside `__init__`
   - **Solution**: Refactored `custom-env.py` to remove tf-agents dependencies entirely

## Project Structure

```
path-recognition-ai/
├── custom-env.py           # Simplified environment (no tf-agents)
├── train_simple.py         # Training script (Recommended)
├── train.py                # Original training script (requires tf-agents)
├── inference_simple.py     # Live video inference (Recommended)
├── inference.py            # Original inference script (requires tf-agents)
├── models/                 # Saved models directory
│   ├── actor_network.h5
│   ├── value_network.h5
│   └── episode_rewards.npy
└── README.md
```

## Installation

### Quick Setup (Recommended)
```bash
# Install dependencies
pip install tensorflow opencv-python numpy

# No need to install tf-agents for the simplified version
```

### Full Setup (if you want to use original scripts)
```bash
# This requires additional system libraries for pygame
# Ubuntu/Debian:
sudo apt-get install libsdl2-dev libsdl2-image-dev libsdl2-mixer-dev libsdl2-ttf-dev libfreetype6-dev

# Then install Python packages
pip install tensorflow tf-agents opencv-python numpy
```

## Usage

### Training the Model

**Recommended (simplified version):**
```bash
python train_simple.py
```

This will:
- Train the actor-critic network for 100 episodes
- Display training progress every 10 episodes
- Save the trained models to `models/` folder
- Save training history to `models/episode_rewards.npy`

Training should take approximately 2-3 minutes on CPU.

**Expected Output:**
```
Starting Training...
Total Episodes: 100
Episode 10/100 | Reward: 35.70 | Avg Reward: 58.30 | Policy Loss: -11.2495 | Value Loss: 109.9943
...
Episode 100/100 | Reward: -10.00 | Avg Reward: 70.30 | Policy Loss: -23.6489 | Value Loss: 170.0338
Training Complete!
Models saved to models/
```

### Running Live Video Inference

**Recommended (simplified version with webcam):**
```bash
python inference_simple.py
```

**With saved video file:**
```bash
python inference_simple.py --video input_video.mp4 --output output_video.mp4
```

**With custom model path:**
```bash
python inference_simple.py --actor-model models/actor_network.h5 --video 0
```

**Controls:**
- Press `q` to quit the inference
- The output displays:
  - Color-coded grid (green = walkable path, red = non-walkable)
  - Direction arrow (blue arrow showing predicted direction)
  - Direction label (LEFT, FORWARD, RIGHT)

## Model Architecture

### Actor Network
- Input: 5×5 observation grid (normalized to 0-1)
- Hidden Layer 1: 64 units (ReLU activation)
- Hidden Layer 2: 64 units (ReLU activation)
- Output: 3 action logits (for left, forward, right)

### Value Network
- Same architecture as Actor Network
- Output: 1 value estimate for baseline advantage calculation

## Training Details

- **Algorithm**: Actor-Critic with Policy Gradient
- **Learning Rate**: 1e-3 (Adam optimizer)
- **Discount Factor**: 0.99
- **Episodes**: 100
- **Steps per Episode**: 500 (max)

## How the Environment Works

The `WalkablePathEnv` simulates a 2D maze where:
- Agent starts at the bottom center (position [64, 127])
- Goal is to reach the top (y ≤ 5)
- Path is randomly generated each episode (sine-wave with noise)
- Agent receives:
  - **+1 reward**: For staying on the path
  - **-10 reward**: For stepping off the path (episode terminates)
  - **+100 reward**: For reaching the top (episode terminates)

## Video Inference Pipeline

The inference script:
1. **Preprocesses** each frame using edge detection and morphological operations
2. **Creates** a 5×5 grid observation from the frame
3. **Predicts** the best action using the trained actor network
4. **Visualizes** the path with color-coded grid overlay
5. **Draws** direction arrows based on the predicted action

## Troubleshooting

### Issue: ModuleNotFoundError for tensorflow
**Solution**: Install with `pip install tensorflow`

### Issue: ModuleNotFoundError for cv2 (OpenCV)
**Solution**: Install with `pip install opencv-python`

### Issue: Model files not found during inference
**Solution**: Make sure to run training first: `python train_simple.py`

### Issue: Webcam not detected
**Solution**: Use a video file instead: `python inference_simple.py --video path/to/video.mp4`

## Next Steps

To extend this project:
1. **Improve environment**: Add more complex path patterns, obstacles
2. **Better preprocessing**: Use CNN feature extraction instead of grid-based
3. **Advanced algorithms**: Implement PPO properly, A3C, or other state-of-the-art methods
4. **Real-world data**: Train on actual road/path videos
5. **Deployment**: Convert models to TensorFlow Lite for mobile devices

## Performance Notes

- Training on CPU: ~2-3 minutes for 100 episodes
- Inference: ~30 FPS on CPU with 480×640 resolution
- GPU recommended for larger models and datasets
