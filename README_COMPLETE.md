# Path Recognition AI - Complete Guide

## ✅ What's Done

- ✓ Model trained and saved to `models/`
- ✓ Inference scripts ready to use
- ✓ Multiple deployment options available

## 🚀 Quick Start in Codespace

### Option 1: Test with Sample Video (Easiest)

```bash
# Create a test video
python create_test_video.py

# Run inference on test video
python inference_simple.py --video test_path_video.mp4
```

### Option 2: Use IP Camera with Stream Relay (Recommended for Real Camera)

**On your LOCAL machine:**

1. Create `relay.py`:
```python
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.request

CAMERA_URL = "http://10.36.141.88:8080/video"

class RelayHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        try:
            response = urllib.request.urlopen(CAMERA_URL, timeout=5)
            self.send_response(200)
            self.send_header('Content-Type', response.headers.get('Content-Type', 'image/jpeg'))
            self.end_headers()
            self.wfile.write(response.read())
        except Exception as e:
            self.send_error(500, str(e))
    
    def log_message(self, *args):
        pass

if __name__ == '__main__':
    server = HTTPServer(('0.0.0.0', 5555), RelayHandler)
    print("Stream relay running on port 5555")
    server.serve_forever()
```

2. Install and run ngrok:
```bash
# Download from https://ngrok.com/download
./ngrok http 5555
```

3. Copy the HTTPS URL from ngrok output (e.g., `https://xxxx-yyyy.ngrok.io`)

4. **In Codespace**, run:
```bash
python ip_camera_inference.py --camera-url https://xxxx-yyyy.ngrok.io/video
```

## 📁 Project Structure

```
path-recognition-ai/
├── train_simple.py              # Simplified training script
├── inference_simple.py          # Video file inference
├── ip_camera_inference.py       # IP camera inference
├── create_test_video.py         # Create synthetic test video
├── diagnose_camera_simple.py    # Network diagnostics
├── custom-env.py                # Training environment
├── models/                      # Trained models
│   ├── actor_network.h5
│   ├── value_network.h5
│   └── episode_rewards.npy
├── SETUP.md                     # Detailed setup guide
├── CODESPACE_SETUP.md           # Codespace-specific guide
└── CAMERA_GUIDE.txt             # Camera troubleshooting
```

## 🎓 Understanding the System

### Architecture

- **Actor Network**: Predicts the best action (LEFT, FORWARD, RIGHT)
- **Value Network**: Estimates expected reward (for training)
- **Environment**: Simulates a 2D maze with a walkable path

### Path Recognition

The system processes video frames by:
1. Converting to grayscale
2. Detecting edges using Canny edge detection
3. Creating a 5×5 grid observation
4. Predicting optimal direction via neural network
5. Overlaying results on the video frame

### Visualizations

- 🟩 **Green Grid Cells**: Areas with detected walkable path
- 🟥 **Red Grid Cells**: Areas without path
- 🔵 **Direction Arrow**: Predicted optimal movement (left/forward/right)
- **FPS Counter**: Processing speed in real-time

## 📊 Training Details

- **Algorithm**: Actor-Critic Policy Gradient
- **Episodes**: 100
- **Learning Rate**: 0.001
- **Discount Factor**: 0.99
- **Network**: Two 64-unit hidden layers

## 🔧 Available Commands

### Training
```bash
# Train the model (main training with tf-agents, requires dependencies)
python train.py

# Simplified training (recommended, no complex dependencies)
python train_simple.py
```

### Inference
```bash
# Test video file
python inference_simple.py --video path/to/video.mp4

# IP camera (with relay)
python ip_camera_inference.py --camera-url http://camera_url

# Save output
python inference_simple.py --video input.mp4 --output output.mp4
```

### Testing
```bash
# Create synthetic test video
python create_test_video.py

# Diagnose camera connectivity
python diagnose_camera_simple.py
```

## 🌐 Deployment Options

### Option 1: Codespace + Stream Relay
- ✅ Works anywhere with internet
- ✅ Can see live feed in browser
- ⚠️ Requires relay server on local machine
- ⚠️ Slight latency (ngrok)

### Option 2: Local Machine
- ✅ Direct camera access
- ✅ Better performance
- ✅ No relay needed
- ⚠️ Limited to your machine

### Option 3: Docker Container
- ✅ Portable and reproducible
- ✅ Can be deployed to cloud
- ⚠️ Still needs camera access

## 📋 Keyboard Controls

While inference is running:
- `q` - Quit the application
- `r` - Toggle recording (if output file specified)

## 🐛 Troubleshooting

### Camera not found in Codespace
→ This is expected! Codespace is network-isolated. Use stream relay method above.

### ImportError for modules
```bash
# Ensure dependencies are installed
pip install tensorflow opencv-python numpy
```

### Model not found
```bash
# Make sure to train first
python train_simple.py
```

### Poor FPS performance
- Reduce frame resolution
- Run on machine with GPU
- Use smaller neural networks

## 📈 Next Steps

1. **Test in Codespace**: Use `create_test_video.py`
2. **Deploy Locally**: Run on your local machine with real camera
3. **Optimize**: Train with more data for better performance
4. **Advanced**: Implement additional features like lane detection

## 💡 Tips for Better Results

1. **Train with Real Data**: The more realistic training data, the better
2. **Augment Data**: Add variations of paths and lighting conditions
3. **Tune Hyperparameters**: Adjust learning rate and discount factor
4. **Use GPU**: Significantly speeds up training (if available)
5. **Collect Path Dataset**: Gather videos of actual paths for training

## 📚 References

- TensorFlow: https://www.tensorflow.org/
- OpenCV: https://opencv.org/
- Reinforcement Learning: https://en.wikipedia.org/wiki/Reinforcement_learning
- Policy Gradient Methods: https://papers.nips.cc/paper/1713-policy-gradient-methods-for-reinforcement-learning-with-function-approximation

## 📝 License

See LICENSE file for details.

---

**Built with ❤️ for autonomous path recognition**
