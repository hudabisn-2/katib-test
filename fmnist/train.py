import argparse
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--batch_size", type=int, default=64)
parser.add_argument("--filters", type=int, default=32)
parser.add_argument("--dense_units", type=int, default=128)
parser.add_argument("--dropout", type=float, default=0.3)
parser.add_argument("--epochs", type=int, default=8)
args = parser.parse_args()

(X_train, y_train), (X_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
X_train = (X_train / 255.0).astype("float32")[..., np.newaxis]
X_test = (X_test / 255.0).astype("float32")[..., np.newaxis]

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.1, shuffle=True, random_state=42
)

model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=(28, 28, 1)),
    tf.keras.layers.Conv2D(args.filters, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Conv2D(args.filters * 2, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(args.dense_units, activation="relu"),
    tf.keras.layers.Dropout(args.dropout),
    tf.keras.layers.Dense(10, activation="softmax"),
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)

class KatibLogger(tf.keras.callbacks.Callback):
    def on_epoch_end(self, epoch, logs=None):
        print(f"epoch={epoch + 1}", flush=True)
        print(f"val_accuracy={logs['val_accuracy']:.4f}", flush=True)
        print(f"val_loss={logs['val_loss']:.4f}", flush=True)

model.fit(
    X_train, y_train,
    epochs=args.epochs,
    batch_size=args.batch_size,
    validation_data=(X_val, y_val),
    callbacks=[KatibLogger()],
    verbose=0,
)

test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"test_accuracy={test_acc:.4f}", flush=True)
