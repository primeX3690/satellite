# syntax=docker/dockerfile:1
# orbital-prime: simulated onboard software image. One image, many roles (satellite node, gateway, ground, orchestrator).
FROM python:3.12-slim-bookworm AS build
RUN apt-get update && apt-get install -y --no-install-recommends build-essential make default-jdk-headless cargo rustc && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . /src
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt \
 && make -C flight/c all && make -C cpp all && make -C java all && (cd rust && cargo build --release)

FROM python:3.12-slim-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends default-jre-headless && rm -rf /var/lib/apt/lists/* \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin opc
COPY --from=build /install /usr/local
WORKDIR /opt/orbital-prime
COPY --from=build --chown=opc:opc /src /opt/orbital-prime
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 10001
EXPOSE 5000 6000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s CMD python -c "import socket;socket.create_connection(('127.0.0.1',5000),2)" || exit 1
ENTRYPOINT ["python", "-m"]
CMD ["comms.node_main", "--help"]
