"""
Heart Disease Classification - TPU Version
==========================================
This is a tweak of the standard Keras structured data example, modified 
to run on a TPU cluster via keras-kinetic.

Make sure you've run:
  pip install keras-kinetic
"""

import kinetic

# --- Kinetic Config ---
# I'm keeping the accelerator as v5litepod-1 since it's easier to snag 
# for a quick run, but feel free to scale up if needed.
@kinetic.run(
    accelerator="v5litepod-1",
    cluster="your-cluster-name",
)
def train_heart_disease_classifier() -> dict:
    """
    Standard pipeline: download the heart disease dataset, prep the 
    tf.data pipelines, build the Keras model, and train on the TPU.
    """

    # Imports happen inside the function because this block gets 
    # serialized and sent to the remote TPU worker.
    import os
    import pandas as pd
    import tensorflow as tf
    import keras
    from keras import layers
    import jax

    # Using JAX backend for that sweet native TPU performance
    os.environ.setdefault("KERAS_BACKEND", "jax")

    # --- 1. Load the Data ---
    # Pulling the CSV directly from the Google storage bucket
    FILE_URL = "http://storage.googleapis.com/download.tensorflow.org/data/heart.csv"
    dataframe = pd.read_csv(FILE_URL)

    # 80/20 split. Using a fixed random state so results are reproducible.
    val_dataframe = dataframe.sample(frac=0.2, random_state=1337)
    train_dataframe = dataframe.drop(val_dataframe.index)
    
    print(f"Dataset Split: {len(train_dataframe)} train, {len(val_dataframe)} val")

    # --- 2. Setup Features ---
    TARGET_FEATURE_NAME = "target"
    NUMERIC_FEATURE_NAMES = ["age", "trestbps", "thalach", "oldpeak", "slope", "chol"]

    # We iterate through the columns to separate the categorical ones and 
    # build a vocab list for each.
    COLUMN_NAMES = list(dataframe.columns)
    CATEGORICAL_FEATURES_WITH_VOCABULARY = {
        feature_name: sorted(
            [
                value if dataframe[feature_name].dtype == "int64" else str(value)
                for value in dataframe[feature_name].unique()
            ]
        )
        for feature_name in COLUMN_NAMES
        if feature_name not in NUMERIC_FEATURE_NAMES + [TARGET_FEATURE_NAME]
    }

    FEATURE_NAMES = NUMERIC_FEATURE_NAMES + list(CATEGORICAL_FEATURES_WITH_VOCABULARY.keys())

    # --- 3. Data Pipelines ---
    def encode_categorical(features, target):
        """Turn strings/ints into binary/one-hot markers inside the graph."""
        for feature_name, vocabulary in CATEGORICAL_FEATURES_WITH_VOCABULARY.items():
            lookup_class = (
                layers.StringLookup
                if features[feature_name].dtype == tf.string
                else layers.IntegerLookup
            )
            index = lookup_class(
                vocabulary=vocabulary,
                mask_token=None,
                num_oov_indices=0,
                output_mode="binary",
            )
            features[feature_name] = index(features[feature_name])
        return dict(features), target

    def dataframe_to_dataset(df):
        df = df.copy()
        labels = df.pop(TARGET_FEATURE_NAME)
        ds = tf.data.Dataset.from_tensor_slices((dict(df), labels))
        ds = ds.map(encode_categorical, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.shuffle(buffer_size=len(df))
        return ds

    # Batching for the TPU. 256 is a good middle ground here.
    GLOBAL_BATCH_SIZE = 256
    train_ds = dataframe_to_dataset(train_dataframe).batch(
        GLOBAL_BATCH_SIZE, drop_remainder=True
    ).prefetch(tf.data.AUTOTUNE)

    val_ds = dataframe_to_dataset(val_dataframe).batch(
        GLOBAL_BATCH_SIZE
    ).prefetch(tf.data.AUTOTUNE)

    # --- 4. The Model ---
    def encode_numerical_feature(feature, name, dataset):
        """Quick helper to normalize our numbers based on the training data."""
        normalizer = layers.Normalization()
        feature_ds = dataset.map(
            lambda x, y: tf.expand_dims(x[name], -1),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        normalizer.adapt(feature_ds)
        return normalizer(feature)

    def create_model_inputs():
        """Set up all the Input layers for our features."""
        inputs = {}
        for feature_name in FEATURE_NAMES:
            if feature_name in CATEGORICAL_FEATURES_WITH_VOCABULARY:
                num_categories = len(CATEGORICAL_FEATURES_WITH_VOCABULARY[feature_name])
                inputs[feature_name] = layers.Input(
                    name=feature_name,
                    shape=(num_categories,),
                    dtype="int64",
                )
            else:
                feature_input = layers.Input(name=feature_name, shape=(1,), dtype="float32")
                inputs[feature_name] = encode_numerical_feature(feature_input, feature_name, train_ds)
        return inputs

    class Classifier(keras.layers.Layer):
        """Simple MLP with a bit of dropout to prevent overfitting."""
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.dense_1 = layers.Dense(32, activation="relu")
            self.dropout = layers.Dropout(0.5)
            self.dense_2 = layers.Dense(1, activation="sigmoid")

        def call(self, inputs):
            x = layers.concatenate(list(inputs.values()))
            x = self.dense_1(x)
            x = self.dropout(x)
            return self.dense_2(x)

        def build(self, input_shape):
            self.built = True

    def create_model():
        all_inputs = create_model_inputs()
        output = Classifier()(all_inputs)
        return keras.Model(all_inputs, output)

    # --- 5. Training Logic ---
    # Spread the work across all available TPU chips
    distribution = keras.distribution.DataParallel(devices=jax.devices())
    keras.distribution.set_distribution(distribution)

    model = create_model()
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
        # We use steps_per_execution to keep the TPU busy 
        # instead of jumping back and forth to the CPU.
        steps_per_execution=8,
    )

    EPOCHS = 50
    history = model.fit(
        train_ds,
        epochs=EPOCHS,
        validation_data=val_ds,
        verbose=2,
    )

    # Wrap up the stats into a dict so we can see them back on our local machine.
    final_stats = {
        "train_loss":     history.history["loss"][-1],
        "train_accuracy": history.history["accuracy"][-1],
        "val_loss":       history.history["val_loss"][-1],
        "val_accuracy":   history.history["val_accuracy"][-1],
        "epochs_run":     EPOCHS,
        "devices":        str(jax.devices()),
    }
    
    print("\nDone training!")
    return final_stats


if __name__ == "__main__":
    print("Sending job to the TPU cluster...")
    results = train_heart_disease_classifier()

    print("\n--- Final Metrics ---")
    print(f"Accuracy: {results['train_accuracy']:.4f} (Train) / {results['val_accuracy']:.4f} (Val)")
    print(f"Loss:     {results['train_loss']:.4f} (Train) / {results['val_loss']:.4f} (Val)")
    print(f"Running on: {results['devices']}")
