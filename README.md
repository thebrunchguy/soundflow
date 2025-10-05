# 🎧 Soundflow - Sound-Triggered Workflow Assistant

A lightweight app that listens to the microphone for short, distinct sounds (like finger snaps), classifies them in real time, and triggers predefined actions (like opening apps or running scripts).

## Features

- **Real-time audio classification** using machine learning
- **Double-snap gesture detection** for reliable triggering
- **Web UI** for easy training and testing
- **Configurable actions** via YAML configuration
- **macOS notifications** and hotkey support
- **Background noise calibration** for different environments

## Quick Start

### 1. Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r soundflow/requirements.txt
```

### 2. Run the Web UI

```bash
cd soundflow
streamlit run simple_ui.py
```

Open http://localhost:8501 in your browser.

### 3. Train Your Model

1. **Calibrate**: Go to the Calibrate tab and measure background noise
2. **Train**: Go to the Train tab and click "Train Snap + Noise"
   - Record 20 snap samples (click button, then snap clearly)
   - Record 20 noise samples (click button, then let ambient noise get captured)
3. **Test**: Go to the Test tab and click "Start Test" to see real-time detection

### 4. Configure Actions

Edit `soundflow/config.yaml` to set what happens on double snap:

```yaml
actions:
  double_snap:
    command: "open -a Notes"  # Change this to any command you want

# Adjust sensitivity for your environment
sensitivity_threshold: 0.20
confidence_threshold: 0.6
```

## Command Line Usage

### Training

```bash
cd soundflow
python train.py --labels snap --per-label 20
```

### Running the Listener

```bash
cd soundflow
python main.py
```

- Double snap within 0.8 seconds to trigger the configured action
- Press F8 (or configure another hotkey) to toggle listening on/off

## Configuration

The `config.yaml` file controls all settings:

- `sensitivity_threshold`: Amplitude gate (0.01-0.5, higher = less sensitive)
- `confidence_threshold`: Model confidence required to trigger (0.1-1.0)
- `double_snap_window_s`: Max time between snaps to count as double snap
- `cooldown_s`: Minimum time between action triggers
- `hotkey`: Keyboard shortcut to toggle listening (e.g., "f8", "cmd+shift+l")
- `notifications`: Enable/disable macOS notifications

## Architecture

- **Audio Capture**: `utils/audio.py` - Real-time microphone input
- **Feature Extraction**: `utils/features.py` - Audio feature computation using librosa
- **Machine Learning**: scikit-learn RandomForest classifier
- **Action Execution**: `utils/actions.py` - Shell command execution
- **Configuration**: `utils/config.py` - YAML config management

## Requirements

- Python 3.8+
- macOS (for notifications and some audio features)
- Microphone access permission

## Troubleshooting

### Microphone Permission
On first run, macOS will ask for microphone permission. Grant it in System Settings → Privacy & Security → Microphone.

### Too Many False Triggers
- Increase `sensitivity_threshold` in config.yaml
- Increase `confidence_threshold` 
- Retrain with more diverse samples

### Not Detecting Snaps
- Decrease `sensitivity_threshold`
- Decrease `confidence_threshold`
- Record more snap samples during training
- Check microphone is working

### Hotkey Not Working
- On Mac, F8 is the media play/pause key. Hold Fn+F8 or change the hotkey in config.yaml
- Try "cmd+shift+l" or another key combination

## License

MIT License - feel free to use and modify!
