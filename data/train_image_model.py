
from pathlib import Path
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# Dataset and model paths
DATA_DIR = Path("data/asl_image_dataset")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 25
SEED = 42


def main():

    if not DATA_DIR.exists():
        raise FileNotFoundError("ASL image dataset folder not found.")

    print("Loading ASL image dataset...")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        label_mode="int"
    )

    class_names = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])

    print("\nAlphabet Classes:", class_names)
    print("Total Classes:", len(class_names))

    if len(class_names) != 24:
        raise ValueError("Expected exactly 24 alphabet classes.")

    AUTOTUNE = tf.data.AUTOTUNE

    train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

    # CNN Model
    model = models.Sequential([
        layers.Input(shape=(128, 128, 3)),

        layers.Rescaling(1.0 / 255),

        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),

        layers.Flatten(),

        layers.Dense(256, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(24, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True
        ),
        ModelCheckpoint(
            filepath=str(MODEL_DIR / "asl_cnn_best.keras"),
            monitor="val_accuracy",
            save_best_only=True
        )
    ]

    print("\nStarting CNN training...")

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks
    )

    model.save(MODEL_DIR / "asl_cnn_model.keras")

    print("\nTraining completed!")
    print("Best model: models/asl_cnn_best.keras")
    print("Final model: models/asl_cnn_model.keras")


if __name__ == "__main__":
    main()
