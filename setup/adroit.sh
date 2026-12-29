#!/usr/bin/env bash
# Set up Adroit Door (programs/adroit/door): gymnasium-robotics 1.4.2, gymnasium 1.4.0, mujoco 3.17.0, Python 3.10.
# Creates envs/adroit and envs/adroit.env.
#   bash setup/adroit.sh
source "$(dirname "$0")/_common.sh"
mkvenv adroit 3.10
uv pip install -q gymnasium==1.4.0 gymnasium-robotics==1.4.2 mujoco==3.17.0 numpy==1.26.4 scipy==1.15.3 \
  imageio==2.38.0 imageio-ffmpeg
install_arise
uv pip install -q numpy==1.26.4 scipy==1.15.3
write_env adroit "$ENVS/adroit/bin/python"
echo "ready: source $ENVS/adroit.env, then"
echo "  \$PY scripts/verify.py adroit/door"
