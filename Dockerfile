# Eagle Eye AI - public showcase image (Hugging Face Spaces, or any Docker host).
#   docker build -t eagle-eye . && docker run -p 7860:7860 eagle-eye
# CPU only: sample clips are shown from their saved GPU analysis (showcase/),
# uploads run detector-only unless the HF_TOKEN secret enables open VLMs.
FROM python:3.11-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces run containers as uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/user/.cache/huggingface \
    EAGLE_EYE_PUBLIC=1 \
    EAGLE_EYE_RUNS_DIR=/home/user/app/showcase/runs \
    EAGLE_EYE_VIDEO_DIR=/home/user/app/showcase/videos
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -r requirements.txt "git+https://github.com/ultralytics/CLIP.git"

COPY --chown=user . .
# Every model is downloaded here, at build time, not on a visitor's first click.
RUN python -m eagleeye.warmup

EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/_stcore/health')" || exit 1
# XSRF protection is off because Spaces serve the app inside an iframe, where
# Streamlit's upload check fails; the app holds no user sessions or secrets.
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", \
     "--server.enableXsrfProtection=false", "--server.enableCORS=false"]
