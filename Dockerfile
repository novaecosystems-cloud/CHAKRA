# Stage 1: Build pure-Rust zero-dependency CHAKRA engine
FROM rust:1-slim AS builder
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

# Stage 2: Minimal Python + curl runtime serving CHAKRA Bloomberg Terminal
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /app

COPY --from=builder /app/target/release/test_subject_1 /app/target/release/test_subject_1
COPY data/market_2000_2026.csv /app/data/market_2000_2026.csv
COPY data/sample_zerodha_holdings.csv /app/data/sample_zerodha_holdings.csv
COPY ledger /app/ledger
COPY web /app/web

ENV PORT=7860
ENV TS1_HOST=0.0.0.0
EXPOSE 7860

CMD ["python3", "web/server.py"]
