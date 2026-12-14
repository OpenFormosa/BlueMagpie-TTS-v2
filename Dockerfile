FROM docker.io/mambaorg/micromamba:2.10.0@sha256:e1476182cd40eb1f7c0cfae4adec9bfd78f3d7f05c61368306abfdc8939c1198

ENV PATH="${MAMBA_ROOT_PREFIX}/bin:${PATH}" \
    AF_FRONTEND_PYTHON="${MAMBA_ROOT_PREFIX}/bin/python" \
    AF_BUNDLE=/assets/BlueMagpie-TTS-v2 \
    AF_TEXT_LM=/assets/barbet-1b-structured-sft \
    PKUSEG_HOME=/opt/pkuseg \
    HF_HOME=/hf-cache \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PYTHONNOUSERSITE=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

USER root
RUN mkdir -p /app /assets /out /hf-cache /opt/pkuseg \
    && chown "$MAMBA_USER:$MAMBA_USER" /app /assets /out /hf-cache /opt/pkuseg
USER $MAMBA_USER
WORKDIR /app

COPY --chown=$MAMBA_USER:$MAMBA_USER requirements.txt ./requirements.txt
COPY --chown=$MAMBA_USER:$MAMBA_USER containers/constraints.txt ./containers/constraints.txt

# Pynini is provided by conda-forge on both Linux architectures. Select the
# PyTorch CPU wheels explicitly so AMD64 builds do not pull in CUDA libraries.
RUN micromamba install --yes --name base --override-channels --channel conda-forge \
        python=3.12 pynini=2.1.7 pip \
    && micromamba clean --all --yes \
    && python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        torch==2.11.0 torchaudio==2.11.0 \
    && python -m pip install --no-cache-dir --constraint containers/constraints.txt -r requirements.txt \
    && python -m pip check \
    && python -c 'import onnxruntime, pynini, torch, torchaudio; assert torch.version.cuda is None'

# Cache the two public segmentation artifacts, not the gated model weights.
RUN python -c 'import spacy_pkuseg; assert spacy_pkuseg.pkuseg(postag=True).cut("今天天氣很好。")'

COPY --chown=$MAMBA_USER:$MAMBA_USER . .
# Check that the full inference code was copied without requiring model weights.
RUN python -c 'import sys; sys.path.insert(0, "/app/renderer-v5"); from engine import Engine'
ENTRYPOINT ["/usr/local/bin/_entrypoint.sh", "python", "/app/containers/entrypoint.py"]
CMD ["--help"]
