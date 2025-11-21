# Imagem base leve - tracking não precisa de GPU nem PyTorch
FROM python:3.10-slim

# Evita prompts interativos durante instalação
ENV DEBIAN_FRONTEND=noninteractive

# Cria usuário kb2
RUN adduser --disabled-password --gecos "" kb2

COPY entrypoint.sh /home/kb2/ 
RUN chown kb2:kb2 /home/kb2/entrypoint.sh

# Instala dependências do sistema (apenas OpenCV)
RUN apt-get update && apt-get install -y \
    sshfs \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgl1 \
    curl \
    procps \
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

# Roda como usuário kb2
USER kb2

# Entrypoint: script de gerenciamento montado via SSHFS
ENTRYPOINT ["/bin/bash", "/nfs/hot/sfw/pfcontrol/automatic/auto_tracking_volumetricas.sh"]
