# Runs on Hugging Face Spaces (Docker SDK) or anywhere Docker runs.
# Set HF_TOKEN (and optionally PITWALL_URL, LLM_MODEL) as secrets/variables.
FROM python:3.13-slim

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" PYTHONUNBUFFERED=1
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

COPY --chown=user . .
# Build the database, race reports and search index (about 15 seconds).
RUN python -m boxbox.build

EXPOSE 7860
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
