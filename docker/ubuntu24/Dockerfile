ARG UBUNTU_BASE=ubuntu:24.04@sha256:c4a8d5503dfb2a3eb8ab5f807da5bc69a85730fb49b5cfca2330194ebcc41c7b
FROM ${UBUNTU_BASE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN install -d \
      /opt/riscv \
      /opt/riscv-fuzz/bin \
      /opt/riscv-fuzz/host-bin \
      /opt/riscv-fuzz/plugins \
      /opt/riscv-fuzz/configs \
      /opt/riscv-fuzz/frontend-react \
      /opt/riscv-fuzz/frontend-vue \
      /opt/riscv-fuzz/host-libs \
      /opt/cx-riscv-cores/artifacts \
      /work/web-runs

COPY dist/docker-binary/riscv/ /opt/riscv/
COPY dist/docker-binary/cx-riscv-cores/artifacts/ /opt/cx-riscv-cores/artifacts/
COPY dist/docker-binary/cx-riscv-cores/env.sh /opt/cx-riscv-cores/env.sh
COPY dist/docker-binary/manifest.sha256 /opt/riscv-fuzz/bundle-manifest.sha256
COPY dist/docker-binary/bin/riscv_fuzz_test /opt/riscv-fuzz/bin/riscv_fuzz_test
COPY dist/docker-binary/bin/riscv-fuzz-web /opt/riscv-fuzz/bin/riscv-fuzz-web
COPY dist/docker-binary/host-bin/ /opt/riscv-fuzz/host-bin/
COPY dist/docker-binary/plugins/ /opt/riscv-fuzz/plugins/
COPY dist/docker-binary/configs/ /opt/riscv-fuzz/configs/
COPY dist/docker-binary/frontend/react/ /opt/riscv-fuzz/frontend-react/
COPY dist/docker-binary/frontend/vue/ /opt/riscv-fuzz/frontend-vue/
COPY dist/docker-binary/host-libs/ /opt/riscv-fuzz/host-libs/
COPY docker/ubuntu24/entrypoint.sh /usr/local/bin/riscv-fuzz-entrypoint
COPY docker/ubuntu24/runtime-env.sh /opt/riscv-fuzz/runtime-env.sh

RUN chmod 755 \
      /usr/local/bin/riscv-fuzz-entrypoint \
      /opt/riscv-fuzz/runtime-env.sh \
      /opt/riscv-fuzz/bin/riscv_fuzz_test \
      /opt/riscv-fuzz/bin/riscv-fuzz-web

ENV PATH=/opt/riscv-fuzz/bin:/opt/riscv-fuzz/host-bin:/opt/riscv/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/riscv-fuzz/host-libs:/opt/riscv/lib
ENV RISCV=/opt/riscv
ENV TOOL_EXTENSION=/opt/riscv/bin
ENV RISCV_FUZZ_PLUGIN_DIRS=/opt/riscv-fuzz/plugins
ENV RISCV_FUZZ_EXEC_TIMEOUT_SECS=180
ENV CX_RISCV_CORES_ENV_FILE=/opt/cx-riscv-cores/env.sh
ENV RISCV_FUZZ_FRONTEND=react
ENV RISCV_FUZZ_WEB_BIND=0.0.0.0:8333
ENV RISCV_FUZZ_WEB_SERVICE_CONFIG=/work/web-runs/service.toml
ENV RISCV_FUZZ_WEB_RUN_ROOT=/work/web-runs
ENV RISCV_FUZZ_WEB_WORKSPACE_ROOT=/opt/riscv-fuzz

EXPOSE 8333

WORKDIR /work

RUN /usr/local/bin/riscv-fuzz-entrypoint riscv_fuzz_test plugin doctor --format json >/tmp/plugin-doctor.json \
  && /usr/local/bin/riscv-fuzz-entrypoint riscv-fuzz-web --help >/tmp/riscv-fuzz-web-help.txt

ENTRYPOINT ["/usr/local/bin/riscv-fuzz-entrypoint"]
CMD ["web"]
