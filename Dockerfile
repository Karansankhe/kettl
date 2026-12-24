FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
ENV UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
# Keep the package versions constrained by the project lock. Resolve only the
# dependencies needed by the CPU wheel, without staging the Linux CUDA stack.
RUN uv export --locked --extra full --no-dev --no-emit-project --no-hashes -o /tmp/constraints.txt \
    && uv venv /opt/venv \
    && uv pip install --python /opt/venv/bin/python --torch-backend cpu --constraints /tmp/constraints.txt ".[full]" \
    && /opt/venv/bin/python -c "import torch; assert torch.version.cuda is None and torch.version.hip is None"

FROM python:3.11-slim
RUN groupadd --gid 10001 openstack && useradd --uid 10001 --gid 10001 --create-home openstack \
    && mkdir /workspace && chown openstack:openstack /workspace
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" HOME=/home/openstack
WORKDIR /workspace
USER openstack
ENTRYPOINT ["kettl"]
CMD ["--help"]
