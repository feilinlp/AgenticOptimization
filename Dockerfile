FROM freqtradeorg/freqtrade:stable

USER root

# 1. Install standard data science libraries from official PyPI
RUN pip install --no-cache-dir scikit-learn joblib pandas

# 2. Install PyTorch (CPU version) separately to keep image small
RUN pip install --no-cache-dir torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cpu

# 3. Install AOF custom dependencies (gymnasium + stable-baselines3)
COPY user_data/requirements.txt /tmp/requirements-custom.txt
RUN pip install --no-cache-dir -r /tmp/requirements-custom.txt

USER ftuser