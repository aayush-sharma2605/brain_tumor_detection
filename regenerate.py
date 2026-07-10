import tensorflow as tf
from train import make_generators, evaluate_model, plot_confusion_matrix, STATIC_DIR
from predict import load_model

model = load_model("models/efficientnet_model.keras")
_, test_gen = make_generators()
y_true, y_pred, loss, acc = evaluate_model(model, test_gen, "EfficientNetB0")
plot_confusion_matrix(y_true, y_pred, "EfficientNetB0", STATIC_DIR)
