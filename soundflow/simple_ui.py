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

# Initialize session state
if 'recording' not in st.session_state:
    st.session_state.recording = False
if 'samples' not in st.session_state:
    st.session_state.samples = []
if 'current_label' not in st.session_state:
    st.session_state.current_label = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False

def calibrate_simple():
    """Calibration step to suggest a sensitivity threshold and optionally write it to config.yaml."""
    st.subheader("Calibrate Background Noise")
    st.write("Stay quiet for 5 seconds while we measure background noise…")

    col1, col2 = st.columns(2)
    suggested = None

    if col1.button("Start Calibration", type="primary"):
        with st.spinner("Measuring background noise…"):
            python_path = "/Users/davidkobrosky/Desktop/snap flow/.venv/bin/python"
            result = subprocess.run([python_path, "calibrate.py"], cwd=Path(__file__).parent, capture_output=True, text=True)
            out = (result.stdout or "") + "\n" + (result.stderr or "")
            for line in out.splitlines():
                if "Suggested sensitivity_threshold:" in line:
                    try:
                        suggested = float(line.split(":")[1].strip())
                    except Exception:
                        suggested = None
            if suggested is not None:
                st.success(f"Suggested sensitivity_threshold: {suggested:.3f}")
                st.session_state["suggested_threshold"] = suggested
            else:
                st.error("Could not parse suggested threshold. See logs below.")
            with st.expander("Calibration output"):
                st.code(out)

    if col2.button("Apply Suggested Threshold to config.yaml"):
        suggested = st.session_state.get("suggested_threshold")
        if suggested is None:
            st.warning("Run calibration first.")
        else:
            cfg_path = Path(__file__).parent / "config.yaml"
            if cfg_path.exists():
                text = cfg_path.read_text()
                import re
                new_text = re.sub(r"(^\s*sensitivity_threshold:\s*)([0-9.]+)", rf"\g<1>{suggested:.2f}", text, flags=re.M)
                cfg_path.write_text(new_text)
                st.success(f"Updated sensitivity_threshold to {suggested:.2f} in config.yaml")
            else:
                st.error("config.yaml not found")

def record_samples_simple(label: str, num_samples: int, sample_rate: int = 16000, threshold: float = 0.05):
    """Simple recording function that works with Streamlit."""
    
    if not st.session_state.recording:
        if st.button(f"Start Recording {label} samples", key=f"start_{label}"):
            st.session_state.recording = True
            st.session_state.current_label = label
            st.session_state.samples = []
            st.rerun()
    else:
        if st.session_state.current_label == label:
            st.info(f"Recording {label}... Make the sound when you see the counter advance!")
            
            # Show progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            # Record samples
            block_size = int(sample_rate * 0.5)
            stream = AudioStream(sample_rate=sample_rate, block_size=block_size)
            
            try:
                stream.start()
                for chunk in stream.chunks():
                    if len(st.session_state.samples) >= num_samples:
                        break
                    
                    amplitude = float(np.max(np.abs(chunk)))
                    if amplitude < threshold:
                        status_text.text(f"Waiting for {label} (Amplitude: {amplitude:.2f})")
                        continue
                    
                    st.session_state.samples.append(chunk.copy())
                    progress = len(st.session_state.samples) / num_samples
                    progress_bar.progress(progress)
                    status_text.text(f"Captured {len(st.session_state.samples)}/{num_samples} samples for '{label}'")
                    
                    if len(st.session_state.samples) >= num_samples:
                        break
                        
            finally:
                stream.stop()
            
            progress_bar.progress(1.0)
            status_text.text(f"✅ Recorded {len(st.session_state.samples)} samples for '{label}'")
            
            if st.button("Done Recording", key=f"done_{label}"):
                st.session_state.recording = False
                st.session_state.current_label = None
                st.rerun()
    
    return st.session_state.samples if st.session_state.current_label == label else []

def train_model_simple(labels, samples_per_label, sample_rate=16000, threshold=0.05):
    """Train model with simple UI."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    
    X, y = [], []
    
    for label in labels:
        st.subheader(f"Record {label} samples")
        samples = record_samples_simple(label, samples_per_label, sample_rate, threshold)
        
        if samples:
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
    st.session_state.model_trained = True
    return clf

def test_listener_simple():
    """Simple test listener."""
    model_path = Path("model/gesture_model.pkl")
    config_path = Path("config.yaml")
    
    if not model_path.exists():
        st.warning("No trained model found. Train a model first!")
        return
    
    cfg = load_config(config_path)
    clf = joblib.load(model_path)
    
    st.info("Click 'Start Test' to begin listening for snaps...")
    
    if st.button("Start Test", type="primary"):
        st.info("Listening... Double snap to trigger action!")
        
        block_size = int(16000 * (cfg.block_ms / 1000.0))
        stream = AudioStream(sample_rate=16000, block_size=block_size)
        
        status = st.empty()
        last_snap_time = None
        last_trigger_time = 0.0
        
        try:
            stream.start()
            for chunk in stream.chunks():
                # Energy gate
                if float(np.max(np.abs(chunk))) < cfg.sensitivity_threshold:
                    status.text("🔴 Listening...")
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
                            status.text("🔥 DOUBLE SNAP! Action triggered!")
                            if cfg.notifications:
                                notify("Soundflow", "Double snap triggered")
                        last_snap_time = None
                    else:
                        last_snap_time = now
                        status.text(f"🟡 First snap detected ({confidence:.2f}) - snap again!")
                else:
                    status.text(f"🟢 Detected: {label} ({confidence:.2f})")
                    
        finally:
            stream.stop()

def main():
    st.title("🎧 Soundflow Trainer")
    
    # Sidebar
    with st.sidebar:
        st.header("Settings")
        sensitivity = st.slider("Sensitivity Threshold", 0.01, 0.5, 0.20, 0.01)
        confidence = st.slider("Confidence Threshold", 0.1, 1.0, 0.6, 0.05)
        samples_per_label = st.number_input("Samples per label", 5, 50, 20)
    
    # Main tabs
    tab0, tab1, tab2, tab3 = st.tabs(["Calibrate", "Train", "Test", "Config"])
    
    with tab0:
        calibrate_simple()
    
    with tab1:
        st.header("Train Model")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Train Snap + Noise", type="primary"):
                train_model_simple(["snap", "noise"], samples_per_label, threshold=sensitivity)
        
        with col2:
            if st.button("Train Snap Only"):
                train_model_simple(["snap"], samples_per_label, threshold=sensitivity)
    
    with tab2:
        st.header("Test Listener")
        test_listener_simple()
    
    with tab3:
        st.header("Configuration")
        if Path("config.yaml").exists():
            with open("config.yaml", "r") as f:
                st.code(f.read(), language="yaml")
        else:
            st.warning("No config.yaml found")

if __name__ == "__main__":
    main()
