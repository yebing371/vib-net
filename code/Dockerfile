FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    VIB_DATA_ROOT=/data \
    VIB_OUTPUT_ROOT=/runs

WORKDIR /opt/vascuimmune-bionet

COPY requirements.txt ./
RUN python -m pip install --upgrade pip==24.3.1 && python -m pip install -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
RUN python -m pip install --no-deps -e .

RUN mkdir -p /data /runs
WORKDIR /opt/vascuimmune-bionet

ENTRYPOINT ["python", "-m"]
CMD ["vascuimmune_bionet.cli.stage2_alignment", "--config-name=main"]
