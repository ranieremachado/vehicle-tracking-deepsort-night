# Imagem base leve - tracking não precisa de GPU
FROM python:3.10-slim

# Evita prompts interativos durante instalação
ENV DEBIAN_FRONTEND=noninteractive

# Instala dependências do sistema (apenas OpenCV)
RUN apt-get update && apt-get install -y \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Define diretório de trabalho
WORKDIR /app

# Copia requirements primeiro (cache Docker)
COPY requirements.txt .

# Instala dependências Python (versão CPU do PyTorch)
RUN pip3 install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip3 install --no-cache-dir -r requirements.txt

# Copia código fonte
COPY src/ ./src/
COPY docs/ ./docs/

# Cria diretórios para dados
RUN mkdir -p /data/videos /data/detections /data/output /data/configs

# Define volumes para dados externos
VOLUME ["/data/videos", "/data/detections", "/data/output", "/data/configs"]

# Define entrypoint
ENTRYPOINT ["python3", "src/tracking_deepsort.py"]

# Comando padrão (pode ser sobrescrito)
CMD ["--help"]
