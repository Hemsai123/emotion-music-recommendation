"""
train.py
────────
Train the facial emotion recognition CNN on the FER-2013 dataset.

Dataset directory expected layout:
    data/
        train/
            angry/
            disgusted/
            fearful/
            happy/
            neutral/
            sad/
            surprised/
        test/
            (same emotion sub-folders)

Download FER-2013: https://www.kaggle.com/datasets/msambare/fer2013
Then run: python train.py
"""

import os
import sys
import logging
import argparse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ─── Argument parsing ────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train Emotion Recognition CNN"
    )
    parser.add_argument("--train-dir",  default="data/train",  help="Training data directory")
    parser.add_argument("--val-dir",    default="data/test",   help="Validation data directory")
    parser.add_argument("--epochs",     type=int, default=75,  help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64,  help="Batch size")
    parser.add_argument("--output",     default="model.h5",    help="Output model weights path")
    return parser.parse_args()


# ─── Main training routine ───────────────────────────────────────────────────

def build_model():
    """Build and compile the CNN architecture."""
    # Deferred import for faster --help response
    import tensorflow as tf
    tf.get_logger().setLevel("ERROR")

    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import (
        Conv2D, MaxPooling2D, Dropout, Flatten, Dense,
        BatchNormalization,
    )
    from tensorflow.keras.optimizers import Adam

    model = Sequential([
        # Block 1
        Conv2D(32, (3, 3), activation="relu", padding="same",
               input_shape=(48, 48, 1), name="conv1_1"),
        BatchNormalization(),
        Conv2D(64, (3, 3), activation="relu", padding="same", name="conv1_2"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        # Block 2
        Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2_1"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Conv2D(128, (3, 3), activation="relu", padding="same", name="conv2_2"),
        BatchNormalization(),
        MaxPooling2D((2, 2)),
        Dropout(0.25),

        # Classifier
        Flatten(),
        Dense(1024, activation="relu"),
        Dropout(0.5),
        Dense(7, activation="softmax"),
    ], name="emotion_cnn")

    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=1e-4),
        metrics=["accuracy"],
    )
    model.summary()
    return model


def train(args: argparse.Namespace) -> None:
    """Run the full training pipeline."""
    # ── Validate dataset directories ────────────────────────────────────────
    for d in (args.train_dir, args.val_dir):
        if not os.path.isdir(d):
            logger.error(
                "Directory '%s' not found.\n"
                "Download FER-2013 from https://www.kaggle.com/datasets/msambare/fer2013\n"
                "and unpack it so that data/train/<emotion>/ directories exist.", d
            )
            sys.exit(1)

    import tensorflow as tf
    from tensorflow.keras.preprocessing.image import ImageDataGenerator
    from tensorflow.keras.callbacks import (
        ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    )

    # ── Data generators ─────────────────────────────────────────────────────
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.15,
    )
    val_datagen = ImageDataGenerator(rescale=1.0 / 255)

    train_gen = train_datagen.flow_from_directory(
        args.train_dir,
        target_size=(48, 48),
        batch_size=args.batch_size,
        color_mode="grayscale",
        class_mode="categorical",
        shuffle=True,
    )
    val_gen = val_datagen.flow_from_directory(
        args.val_dir,
        target_size=(48, 48),
        batch_size=args.batch_size,
        color_mode="grayscale",
        class_mode="categorical",
        shuffle=False,
    )

    logger.info(
        "Training classes: %s", train_gen.class_indices
    )

    # ── Model ───────────────────────────────────────────────────────────────
    model = build_model()

    # ── Callbacks ───────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            args.output,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    # ── Training ────────────────────────────────────────────────────────────
    steps_per_epoch  = max(train_gen.samples // args.batch_size, 1)
    validation_steps = max(val_gen.samples   // args.batch_size, 1)

    logger.info("Starting training for %d epochs …", args.epochs)
    history = model.fit(
        train_gen,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=val_gen,
        validation_steps=validation_steps,
        callbacks=callbacks,
    )

    # Save final weights (best already saved by ModelCheckpoint)
    model.save_weights(args.output.replace(".h5", "_final_weights.h5"))
    logger.info("Training complete. Best model saved to '%s'.", args.output)

    # ── Quick evaluation ────────────────────────────────────────────────────
    val_loss, val_acc = model.evaluate(val_gen, verbose=0)
    logger.info("Validation — loss: %.4f  accuracy: %.2f%%", val_loss, val_acc * 100)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    train(parse_args())
