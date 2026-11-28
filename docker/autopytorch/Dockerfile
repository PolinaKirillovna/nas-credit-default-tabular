# Auto-PyTorch officially supports Linux + Python 3.8 only, so it runs in a
# linux/amd64 container; data and results are exchanged via a bind mount.
FROM --platform=linux/amd64 python:3.8-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential swig git && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir "numpy<1.24" "pandas<2" "scikit-learn>=0.24,<1.3" pyarrow && \
    pip install --no-cache-dir autoPyTorch==0.2.1

# The slim image has no X/GL shared libraries; imgaug (pulled in by Auto-PyTorch's
# image pipeline) imports cv2 at startup, so replace opencv with the headless build.
RUN pip uninstall -y opencv-python && pip install --no-cache-dir opencv-python-headless

# autoPyTorch 0.2.1 predates ConfigSpace 0.7's API change (CategoricalHyperparameter
# no longer accepts default_value=None); pin the contemporary version.
RUN pip install --no-cache-dir "ConfigSpace>=0.5,<0.7"

WORKDIR /work
COPY run_autopytorch.py /work/run_autopytorch.py

ENTRYPOINT ["python", "/work/run_autopytorch.py"]
