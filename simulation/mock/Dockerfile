FROM python:3.11-slim

WORKDIR /app

COPY simulation/ /app/simulation/

ENV PYTHONPATH=/app
EXPOSE 8080

CMD ["python", "-m", "simulation.mock.server", "--port", "8080", "--profile", "/app/simulation/mock/delay_profile.json"]
