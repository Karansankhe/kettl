FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9.17 /uv /usr/local/bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv UV_NO_CACHE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /build
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable

FROM python:3.11-slim
RUN groupadd --gid 10001 openstack && useradd --uid 10001 --gid 10001 --create-home openstack \
    && mkdir /workspace && chown openstack:openstack /workspace
COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}" HOME=/home/openstack
WORKDIR /workspace
USER openstack
ENTRYPOINT ["open-stack-llm"]
CMD ["--help"]

