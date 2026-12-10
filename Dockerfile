FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir .

COPY configs ./configs
COPY data ./data

RUN useradd --create-home runner && chown -R runner /app
USER runner

ENTRYPOINT ["clinical-eval"]
CMD ["run", "configs/smoke.yaml"]
