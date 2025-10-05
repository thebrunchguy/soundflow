import streamlit as st
import time
import numpy as np
from pathlib import Path
import joblib
import subprocess
import threading

from utils.audio import AudioStream
from utils.features import extract_features_from_audio
from utils.config import load_config
from utils.notify import notify

st.set_page_config(page_title="Soundflow Trainer", layout="wide")

def record_samples_ui(label: str, num_samples: int, sample_rate: int = 16000, threshold: float = 0.05):
    """Record samples with UI feedback."""
    block_size = int(sample_rate * 0.5)  # 500ms chunks
    stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
    
    samples = []
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # Wait for user to be ready
    if st.button(f"Start Recording {label} samples", key=f"start_{label}"):
        try:
            stream.start()
            status_text.text(f"Recording {label}... Make the sound when you see the counter advance!")
            
            for i, chunk in enumerate(stream.chunks()):
                if len(samples) >= num_samples:
                    break
                    
                # Energy gate
                if float(np.max(np.abs(chunk))) < threshold:
                    continue
                    
                samples.append(chunk.copy())
                progress = (len(samples) / num_samples)
                progress_bar.progress(progress)
                status_text.text(f"Captured {len(samples)}/{num_samples} samples for '{label}' - KEEP MAKING THE SOUND!")
                
                if len(samples) >= num_samples:
                    break
                    
        finally:
            stream.stop()
        
        progress_bar.progress(1.0)
        status_text.text(f"✅ Recorded {len(samples)} samples for '{label}'")
    
    return samples

def train_model_ui(labels, samples_per_label, sample_rate=16000, threshold=0.05):
    """Train model with UI feedback."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    X, y = [], []
    
    for label in labels:
        st.write(f"Recording {samples_per_label} samples for '{label}'...")
        samples = record_samples_ui(label, samples_per_label, sample_rate, threshold)
        
        if samples:  # Only process if samples were recorded
            for sample in samples:
                features = extract_features_from_audio(sample, sample_rate)
                X.append(features)
                y.append(label)
        else:
            st.warning(f"No samples recorded for {label}. Click the button to start recording.")
            return None
    
    if not X:
        st.error("No samples recorded!")
        return None
    
    X = np.vstack(X)
    y = np.array(y)
    
    # Train model
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    
    # Save model
    model_path = Path("model/gesture_model.pkl")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(clf, model_path)
    
    st.success(f"Model trained! Accuracy: {accuracy:.2f}")
    return clf

def train_snap_noise_ui(samples_per_label, sample_rate=16000, threshold=0.05):
    """Train snap + noise with separate recording sessions."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    X, y = [], []
    
    # Record snap samples
    st.subheader("Record Snap Samples")
    snap_samples = record_samples_ui("snap", samples_per_label, sample_rate, threshold)
    
    if not snap_samples:
        st.error("No snap samples recorded!")
        return None
    
    for sample in snap_samples:
        features = extract_features_from_audio(sample, sample_rate)
        X.append(features)
        y.append("snap")
    
    # Record noise samples
    st.subheader("Record Noise Samples")
    noise_samples = record_samples_ui("noise", samples_per_label, sample_rate, threshold)
    
    if not noise_samples:
        st.error("No noise samples recorded!")
        return None
    
    for sample in noise_samples:
        features = extract_features_from_audio(sample, sample_rate)
        X.append(features)
        y.append("noise")
    
    if not X:
        st.error("No samples recorded!")
        return None
    
    X = np.vstack(X)
    y = np.array(y)
    
    # Train model
    clf = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=42))
    ])
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf.fit(X_train, y_train)
    accuracy = clf.score(X_test, y_test)
    
    # Save model
    model_path = Path("model/gesture_model.pkl")
    model_path.parent.mkdir(exist_ok=True)
    joblib.dump(clf, model_path)
    
    st.success(f"Model trained! Accuracy: {accuracy:.2f}")
    return clf

def test_listener_ui(model_path, config_path):
    """Test listener with UI feedback."""
    cfg = load_config(config_path)
    clf = joblib.load(model_path)
    
    block_size = int(16000 * (cfg.block_ms / 1000.0))
    stream = AudioStream(sample_rate=16000, block_size=block_size)
    
    status = st.empty()
    last_trigger = st.empty()
    
    listening = True
    
    def listen():
        nonlocal listening
        last_snap_time = None
        last_trigger_time = 0.0
        
        try:
            stream.start()
            for chunk in stream.chunks():
                if not listening:
                    break
                    
                # Energy gate
                if float(np.max(np.abs(chunk))) < cfg.sensitivity_threshold:
                    continue
                
                features = extract_features_from_audio(chunk, 16000)
                
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba([features])[0]
                    pred_idx = int(np.argmax(probs))
                    label = str(clf.classes_[pred_idx])
                    confidence = float(probs[pred_idx])
                else:
                    label = str(clf.predict([features])[0])
                    confidence = 1.0
                
                now = time.time()
                
                # Double snap logic
                if label.lower() == "snap" and confidence >= cfg.confidence_threshold:
                    if last_snap_time and (now - last_snap_time) <= cfg.double_snap_window_s:
                        # Double snap detected
                        if now - last_trigger_time >= cfg.cooldown_s:
                            subprocess.Popen(cfg.actions["double_snap"]["command"], shell=True)
                            last_trigger_time = now
                            last_trigger.text(f"🎯 Double snap triggered! ({confidence:.2f})")
                            if cfg.notifications:
                                notify("Soundflow", "Double snap triggered")
                        last_snap_time = None
                    else:
                        last_snap_time = now
                        status.text(f"👆 First snap detected ({confidence:.2f})")
                else:
                    status.text(f"Listening... (detected: {label} {confidence:.2f})")
                    
        finally:
            stream.stop()
    
    if st.button("Start Listening"):
        listening = True
        thread = threading.Thread(target=listen)
        thread.daemon = True
        thread.start()
    
    if st.button("Stop Listening"):
        listening = False

def calibrate_ui():
    """Calibration step with visual feedback."""
    st.subheader("Step 1: Calibrate Background Noise")
    st.write("Stay quiet for 5 seconds while we measure background noise...")
    
    if st.button("Start Calibration", type="primary"):
        with st.spinner("Measuring background noise..."):
            # Run calibration
            python_path = "/Users/davidkobrosky/Desktop/snap flow/.venv/bin/python"
            result = subprocess.run([python_path, "calibrate.py"], 
                                  cwd=Path(__file__).parent, 
                                  capture_output=True, text=True)
            
            if result.returncode == 0:
                output = result.stdout
                # Extract suggested threshold
                for line in output.split('\n'):
                    if 'Suggested sensitivity_threshold:' in line:
                        suggested = float(line.split(':')[1].strip())
                        st.success(f"Calibration complete! Suggested threshold: {suggested:.3f}")
                        return suggested
            else:
                st.error("Calibration failed")
                return 0.20
    return 0.20

def test_snap_detection_ui(model_path, config_path, threshold=0.20):
    """Test mode that lights up when snaps are detected."""
    cfg = load_config(config_path)
    clf = joblib.load(model_path)
    
    block_size = int(16000 * (cfg.block_ms / 1000.0))
    stream = AudioStream(sample_rate=16000, block_size=block_size)
    
    # Visual indicators
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Sensitivity", f"{threshold:.3f}")
    with col2:
        detection_status = st.empty()
    with col3:
        confidence_display = st.empty()
    
    # Big visual indicator
    visual_indicator = st.empty()
    
    listening = False
    last_snap_time = None
    
    def listen():
        nonlocal listening, last_snap_time
        last_trigger_time = 0.0
        
        try:
            stream.start()
            for chunk in stream.chunks():
                if not listening:
                    break
                    
                # Energy gate
                if float(np.max(np.abs(chunk))) < threshold:
                    visual_indicator.markdown("🔴 **Listening...**")
                    detection_status.text("Waiting for sound...")
                    confidence_display.text("")
                    continue
                
                features = extract_features_from_audio(chunk, 16000)
                
                if hasattr(clf, "predict_proba"):
                    probs = clf.predict_proba([features])[0]
                    pred_idx = int(np.argmax(probs))
                    label = str(clf.classes_[pred_idx])
                    confidence = float(probs[pred_idx])
                else:
                    label = str(clf.predict([features])[0])
                    confidence = 1.0
                
                now = time.time()
                
                # Visual feedback
                if label.lower() == "snap" and confidence >= cfg.confidence_threshold:
                    visual_indicator.markdown("🟢 **SNAP DETECTED!**")
                    detection_status.text(f"Detected: {label}")
                    confidence_display.text(f"Confidence: {confidence:.2f}")
                    
                    # Double snap logic
                    if last_snap_time and (now - last_snap_time) <= cfg.double_snap_window_s:
                        visual_indicator.markdown("🔥 **DOUBLE SNAP!**")
                        if now - last_trigger_time >= cfg.cooldown_s:
                            subprocess.Popen(cfg.actions["double_snap"]["command"], shell=True)
                            last_trigger_time = now
                            if cfg.notifications:
                                notify("Soundflow", "Double snap triggered")
                        last_snap_time = None
                    else:
                        last_snap_time = now
                        visual_indicator.markdown("🟡 **First snap - snap again!**")
                else:
                    visual_indicator.markdown("🟠 **Other sound detected**")
                    detection_status.text(f"Detected: {label}")
                    confidence_display.text(f"Confidence: {confidence:.2f}")
                    
        finally:
            stream.stop()
    
    col_start, col_stop = st.columns(2)
    
    with col_start:
        if st.button("Start Snap Test", type="primary"):
            listening = True
            thread = threading.Thread(target=listen)
            thread.daemon = True
            thread.start()
    
    with col_stop:
        if st.button("Stop Test"):
            listening = False
            visual_indicator.markdown("🔴 **Stopped**")

def main():
    st.title("🎧 Soundflow Trainer")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("Settings")
        sensitivity = st.slider("Sensitivity Threshold", 0.01, 0.5, 0.20, 0.01)
        confidence = st.slider("Confidence Threshold", 0.1, 1.0, 0.6, 0.05)
        samples_per_label = st.number_input("Samples per label", 5, 50, 20)
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs(["Calibrate", "Train", "Test", "Config"])
    
    with tab1:
        st.header("Step 1: Calibrate Background Noise")
        suggested_threshold = calibrate_ui()
        
        if suggested_threshold != 0.20:
            st.info(f"💡 Update the sensitivity threshold in the sidebar to {suggested_threshold:.3f}")
    
    with tab2:
        st.header("Step 2: Train Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Train Snap + Noise", type="primary"):
                model = train_snap_noise_ui(samples_per_label, threshold=sensitivity)
                if model:
                    st.success("Model saved!")
        
        with col2:
            if st.button("Train Snap Only"):
                with st.spinner("Training model..."):
                    model = train_model_ui(["snap"], samples_per_label, threshold=sensitivity)
                    if model:
                        st.success("Model saved!")
    
    with tab3:
        st.header("Step 3: Test Snap Detection")
        
        model_path = Path("model/gesture_model.pkl")
        config_path = Path("config.yaml")
        
        if model_path.exists():
            test_snap_detection_ui(model_path, config_path, threshold=sensitivity)
        else:
            st.warning("No trained model found. Train a model first!")
    
    with tab4:
        st.header("Configuration")
        
        # Show current config
        if Path("config.yaml").exists():
            with open("config.yaml", "r") as f:
                st.code(f.read(), language="yaml")
        else:
            st.warning("No config.yaml found")

if __name__ == "__main__":
    main()
