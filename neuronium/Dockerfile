# Neuronium in a container: the agent's commands and code run inside it, not on your computer.
#   docker compose run --rm neuronium neuronium setup    # once: the questions (a model, search, voice, Telegram)
#   docker compose up -d                                 # the Telegram bot, restarted with the computer
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 agent && mkdir -p /home/agent/work && chown agent:agent /home/agent/work
COPY . /tmp/neuronium
RUN pip install --no-cache-dir --disable-pip-version-check "/tmp/neuronium[pdf]" && rm -rf /tmp/neuronium
USER agent
WORKDIR /home/agent/work
ENV PYTHONUNBUFFERED=1
CMD ["sh", "-c", "[ -d .neuronium ] || neuronium init . >/dev/null; exec neuronium telegram run"]
