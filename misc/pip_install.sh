#!/bin/bash
### Install the package with a given type in a defined conda environment with a define python version,
### and call it to check if it works
### example usage:
### ./pip_install.sh stable my_env 3.11
set -e -u

INSTALL_TYPE=$1 # stable, loose, etc..
ENV_NAME=${2:-mhc}
PYTHON_VERSION=${3:-3.11}

conda create -n $ENV_NAME python=$PYTHON_VERSION -y

if [ "$INSTALL_TYPE" = "loose" ]; then
  INSTALL_STRING=""
else
  INSTALL_STRING="[${INSTALL_TYPE}]"
fi

# print pip environment for reproducibility
conda run -n $ENV_NAME --no-capture-output pip freeze

# conda 'run' vs. 'activate', cf. https://stackoverflow.com/a/72395091
CONSTRAINT_ARGS=()
if [ "$PYTHON_VERSION" = "3.11" ]; then
  CONSTRAINT_ARGS=(-c ../requirements/constraints-cpu-py311.txt)
  conda run -n "$ENV_NAME" --no-capture-output pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cpu
fi
conda run -n $ENV_NAME --no-capture-output pip install -e "../.$INSTALL_STRING" "${CONSTRAINT_ARGS[@]}"
conda run -n "$ENV_NAME" --no-capture-output pip check

conda run -n $ENV_NAME --no-capture-output pip freeze

# Installation must not implicitly download models or launch inference.
conda run -n $ENV_NAME --no-capture-output fennomix-mhc --help
