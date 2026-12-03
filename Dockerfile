FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends curl xz-utils libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libsm6 \
 && curl -L https://download.blender.org/release/Blender4.2/blender-4.2.3-linux-x64.tar.xz | tar -xJ -C /opt && rm -rf /var/lib/apt/lists/*
ENV BLENDER_BIN=/opt/blender-4.2.3-linux-x64/blender MESHFORGE_DATA=/data
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir .
EXPOSE 8000
CMD ["meshforge-mcp", "--http"]
