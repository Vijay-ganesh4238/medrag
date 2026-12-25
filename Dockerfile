# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision && \
    python -c "from pathlib import Path; skip=('torch==','torch>=','torch~=','torchvision==','torchvision>=','torchvision~=','nvidia-'); lines=[l for l in Path('requirements.txt').read_text(encoding='utf-8-sig').splitlines() if l.strip() and not l.strip().lower().startswith(skip) and l.strip().lower() not in {'torch','torchvision'}]; Path('/tmp/req.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')" && \
    pip install -r /tmp/req.txt && \
    rm -f /tmp/req.txt

COPY *.py pytest.ini ./
COPY src ./src

EXPOSE 8000 8501

CMD ["fastapi", "run", "api.py", "--host", "0.0.0.0", "--port", "8000"]
