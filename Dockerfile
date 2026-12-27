FROM node:22-slim AS web
WORKDIR /build/web
COPY web/package.json web/package-lock.json ./
RUN npm ci --ignore-scripts
COPY web/ ./
COPY examples/ ../examples/
RUN npm run build

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CIPHER_LAB_CONTAINER_BIND=1
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home solver
WORKDIR /app
COPY pyproject.toml LICENSE NOTICE CITATION.cff README.md ./
COPY cipher_methods/ cipher_methods/
COPY --from=web /build/web/dist/ cipher_methods/ui/dist/
RUN python -m pip install --no-cache-dir ".[fast-gpu]"
USER solver
EXPOSE 8765
ENTRYPOINT ["cipher-lab", "ui", "--port", "8765"]
