import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from mtcnn import MTCNN
import tempfile
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing.image import ImageDataGenerator

st.set_page_config(page_title="DeepFake Detection Pro+", layout="wide")

st.title("🎭 DeepFake Detection System")
st.markdown("Fine-Tuned XceptionNet | FaceForensics++ | MTCNN")

# Load model
model = tf.keras.models.load_model("pretrained_model/xception_model.h5")
detector = MTCNN()

# Sidebar
st.sidebar.header("Model Information")
st.sidebar.write("Architecture: XceptionNet")
st.sidebar.write("Face Detector: MTCNN")
st.sidebar.write("Input Size: 299x299")

# ===============================
# 🎥 PART 1: VIDEO PREDICTION
# ===============================

uploaded_video = st.file_uploader("Upload Video", type=["mp4"])

if uploaded_video:

    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_video.read())

    st.video(uploaded_video)

    cap = cv2.VideoCapture(tfile.name)

    predictions = []
    frame_indices = []
    frame_number = 0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    progress = st.progress(0)

    st.info("Processing video...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % 10 == 0:

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            faces = detector.detect_faces(rgb)

            # ✅ Skip frames with no face
            if len(faces) == 0:
                frame_number += 1
                continue

            x, y, w, h = faces[0]['box']
            x, y = max(0, x), max(0, y)
            face = frame[y:y+h, x:x+w]

            face = cv2.resize(face, (299, 299))
            face = face / 255.0
            face = np.expand_dims(face, axis=0)

            pred = model.predict(face, verbose=0)[0][0]
            fake_prob = 1 - pred

            predictions.append(fake_prob)
            frame_indices.append(frame_number)

        frame_number += 1
        if total_frames > 0:
            progress.progress(min(frame_number / total_frames, 1.0))

    cap.release()

    if len(predictions) == 0:
        st.error("No valid faces detected.")
    else:

        predictions = np.array(predictions)

        # ✅ Median aggregation (robust)
        final_fake_score = np.median(predictions)

        fake_conf = final_fake_score * 100
        real_conf = (1 - final_fake_score) * 100

        st.markdown("## 🔍 Final Decision")

        col1, col2 = st.columns(2)
        col1.metric("Fake Probability", f"{fake_conf:.2f}%")
        col2.metric("Real Probability", f"{real_conf:.2f}%")

        if final_fake_score > 0.5:
            st.error("🚨 FINAL RESULT: FAKE VIDEO")
        else:
            st.success("✅ FINAL RESULT: REAL VIDEO")

        # 📈 Frame graph
        st.markdown("## 📈 Frame-Level Fake Probability")
        fig1, ax1 = plt.subplots()
        ax1.plot(frame_indices, predictions)
        ax1.set_xlabel("Frame Number")
        ax1.set_ylabel("Fake Probability")
        ax1.set_title("Fake Probability Across Frames")
        st.pyplot(fig1)

        # 📊 Confidence graph
        st.markdown("## 📊 Confidence Distribution")
        fig2, ax2 = plt.subplots()
        ax2.bar(["Real", "Fake"], [real_conf, fake_conf], color=["green", "red"])
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("Confidence (%)")
        st.pyplot(fig2)

# ===============================
# 📊 PART 2: MODEL EVALUATION
# ===============================

st.markdown("---")
st.header("📊 Model Evaluation (Validation Dataset)")

if st.button("Run Evaluation"):

    try:
        st.info("Loading dataset...")

        val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
            "dataset/val",
            target_size=(299, 299),
            batch_size=32,
            class_mode='binary',
            shuffle=False
        )

        st.write(f"Total Images Found: {val_gen.samples}")

        if val_gen.samples == 0:
            st.error("❌ No images found in dataset/val folder!")
        else:
            st.info("Running evaluation...")

            preds = model.predict(val_gen)
            y_pred = (preds > 0.5).astype(int)
            y_true = val_gen.classes

            # ✅ Metrics
            accuracy = accuracy_score(y_true, y_pred)
            precision = precision_score(y_true, y_pred)
            recall = recall_score(y_true, y_pred)
            f1 = f1_score(y_true, y_pred)

            st.subheader("📄 Metrics")
            st.write(f"Accuracy: {accuracy*100:.2f}%")
            st.write(f"Precision: {precision*100:.2f}%")
            st.write(f"Recall: {recall*100:.2f}%")
            st.write(f"F1-score: {f1*100:.2f}%")

            # ✅ Detailed report (IMPORTANT)
            st.subheader("📊 Classification Report")
            report = classification_report(y_true, y_pred)
            st.text(report)

            # ✅ Confusion Matrix
            st.subheader("🔢 Confusion Matrix")
            cm = confusion_matrix(y_true, y_pred)
            fig_cm, ax_cm = plt.subplots()
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
            st.pyplot(fig_cm)

            # ✅ ROC Curve
            st.subheader("📉 ROC Curve")
            fpr, tpr, _ = roc_curve(y_true, preds)
            roc_auc = auc(fpr, tpr)

            fig_roc, ax_roc = plt.subplots()
            ax_roc.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.legend()
            st.pyplot(fig_roc)

            st.write(f"AUC Score: {roc_auc:.4f}")

    except Exception as e:
        st.error(f"Error: {str(e)}")