import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator

model = tf.keras.models.load_model("pretrained_model/xception_model.h5")

val_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
    "dataset/val",
    target_size=(299,299),
    batch_size=32,
    class_mode='binary',
    shuffle=False
)

preds = model.predict(val_gen)
y_pred = (preds > 0.5).astype(int)
y_true = val_gen.classes

print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred))

fpr, tpr, _ = roc_curve(y_true, preds)
roc_auc = auc(fpr, tpr)

plt.plot(fpr, tpr)
plt.title(f"ROC Curve (AUC={roc_auc:.4f})")
plt.savefig("roc_curve.png")

print("AUC Score:", roc_auc)