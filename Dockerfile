# Imagem base leve - tracking não precisa de GPU nem PyTorch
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

# Instala dependências Python
RUN pip3 install --no-cache-dir -r requirements.txt

# Copia código fonte
COPY src/ ./src/
COPY docs/ ./docs/
COPY auto_tracking.sh ./

# Torna script executável
RUN chmod +x auto_tracking.sh

# Cria estrutura de diretórios (mesmos caminhos do host)
RUN mkdir -p /nfs/hot/videos /nfs/hot/detections /nfs/hot/output /nfs/hot/configs

# Variáveis de ambiente (podem ser sobrescritas)
ENV BASE_DIR=/nfs/hot
ENV MIN_FRAMES=5
ENV WATCH_INTERVAL=30

# Entrypoint padrão: modo automático (watch)
ENTRYPOINT ["./auto_tracking.sh"]

# Modo alternativo: rodar tracking manual
# docker run ... vehicle-tracking-deepsort python3 src/tracking_deepsort.py --help
