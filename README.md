# TPUs Exploration

A repository dedicated to exploring, experimenting, and benchmarking deep learning workloads on Google Cloud TPUs using modern **Keras 3** (with the JAX backend) and **`keras-kinetic`**.

---

## 📁 Repository Structure

```text
tpus-exploration/
├── examples/
│   └── heart_disease_kinetic.py   # Structured data classification on TPU via Kinetic
└── README.md
```

---

## 🚀 Overview of Examples

### 1. Heart Disease Classification (`examples/heart_disease_kinetic.py`)
Demonstrates how to adapt a standard Keras structured data classification pipeline to execute remotely on a Cloud TPU cluster using `keras-kinetic`:
* **Dataset:** Heart disease CSV dataset loaded directly from Google Cloud Storage.
* **Feature Engineering:** Preprocessing and encoding of numerical features (via `layers.Normalization`) and categorical features (via `layers.StringLookup` / `layers.IntegerLookup`).
* **Backend:** JAX (`KERAS_BACKEND="jax"`) for native TPU performance.
* **Distribution Strategy:** `keras.distribution.DataParallel` distributed across all TPU devices/chips.
* **TPU Optimization:** `steps_per_execution=8` to minimize host-to-device communication overhead.

---

## 🛠️ Prerequisites & Setup

### 1. Install Dependencies

Ensure you have Python 3.10+ installed, then install the dependencies:

```bash
# Using requirements.txt
pip install -r requirements.txt

# Or install in editable mode with development tools
pip install -e ".[dev]"
```

### 2. Configure Cluster Settings

Copy the example environment file and configure your cluster name:

```bash
cp .env.example .env
```

In [`examples/heart_disease_kinetic.py`](examples/heart_disease_kinetic.py):
```python
@kinetic.run(
    accelerator="v5litepod-1",    # e.g., v5litepod-1, v4-8, etc.
    cluster="your-cluster-name",  # Name of your configured Kinetic TPU cluster
)
```

---

## 🏃 Running Examples

To execute the heart disease classifier on your TPU cluster:

```bash
python examples/heart_disease_kinetic.py
```

Upon execution, `keras-kinetic` serializes the function, provisions/connects to the specified remote TPU worker, trains the model, and reports metrics back to your local environment.

---

## 💡 Best Practices for TPU Training

* **JAX Backend:** Setting `KERAS_BACKEND=jax` allows Keras models to compile efficiently into XLA primitives optimized for TPU matrix multiplication units (MXUs).
* **Batch Sizing:** Use batch sizes that are multiples of 8 or 128 (e.g., 128, 256) to fully saturate TPU cores and avoid padding overhead.
* **`steps_per_execution`:** Pass `steps_per_execution` to `model.compile()` to aggregate multiple training steps per TPU invocation, reducing CPU-device synchronization latency.
