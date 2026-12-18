FROM python:3.10-slim
WORKDIR /app
RUN pip install --no-cache-dir tensorflow-cpu==2.15.0 scikit-learn numpy
RUN python -c "import tensorflow as tf; tf.keras.datasets.fashion_mnist.load_data()"
COPY train.py .
