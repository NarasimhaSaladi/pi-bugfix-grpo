FROM node:22-bookworm-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pytest git ripgrep fd-find ca-certificates \
    && ln -s /usr/bin/fdfind /usr/local/bin/fd \
    && ln -s /usr/bin/python3 /usr/local/bin/python \
    && rm -rf /var/lib/apt/lists/*

RUN npm install -g --ignore-scripts @earendil-works/pi-coding-agent@1.12.0

COPY models.json /home/node/.pi/agent/models.json
RUN mkdir -p /work && chown -R node:node /work /home/node/.pi

USER node
WORKDIR /work
