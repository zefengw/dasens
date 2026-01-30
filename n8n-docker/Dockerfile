# FROM n8nio/n8n:latest

# USER root

# # Install system dependencies for building Python 3.11.12
# RUN apk add --no-cache \
#     build-base \
#     libffi-dev \
#     openssl-dev \
#     zlib-dev \
#     xz-dev \
#     readline-dev \
#     sqlite-dev \
#     wget \
#     make \
#     gcc \
#     musl-dev \
#     bzip2-dev \
#     ncurses-dev \
#     libuuid \
#     tk

# # Download and compile Python 3.11.12 from source
# RUN wget https://www.python.org/ftp/python/3.11.12/Python-3.11.12.tgz && \
#     tar -xzf Python-3.11.12.tgz && \
#     cd Python-3.11.12 && \
#     ./configure --enable-optimizations && \
#     make -j$(nproc) && \
#     make altinstall && \
#     cd .. && rm -rf Python-3.11.12 Python-3.11.12.tgz

# # Symlink new Python version
# RUN ln -sf /usr/local/bin/python3.11 /usr/bin/python3 && \
#     ln -sf /usr/local/bin/pip3.11 /usr/bin/pip3

# # Install pip version 23.3.1 (latest for Python 3.11.12)
# RUN pip3 install --upgrade "pip==23.3.1"

# # Create script directory
# RUN mkdir -p /home/node/python_scripts && \
#     chown -R node:node /home/node/python_scripts

# RUN mkdir -p /home/node/venv && \
#     chown -R node:node /home/node/venv

# USER node

# # Install pipx with break-system-packages flag
# RUN python3 -m pip install --user --break-system-packages pipx

# # Add pipx to PATH
# ENV PATH="/home/node/.local/bin:$PATH"

# WORKDIR /home/node

FROM docker.n8n.io/n8nio/n8n

# Switch to root user for package installation
USER root

# Install Python, pip, and libraries
RUN apk update && apk add --no-cache python3 py3-pip py3-setuptools py3-wheel gcc musl-dev libffi-dev make

# Switch back to node user
USER node

