#!/usr/bin/env bash
# bootstrap.sh — first-boot install + idempotent re-run after stop/start.
# Repo: voxeloai/dvlt (fork of nv-tlabs/dvlt) — "Déjà View".
#
# Variant: BYPASS-CONDA (uv venv). 5th instance of runpod-persistent-gpu-pod.
#
# WHY THIS ONE IS LEAN: dvlt is a pure-PyTorch transformer (looping attention +
# DINOv2 backbone). It has NO custom CUDA kernels, NO git+ deps, NO submodules.
# Install is just: torch (pinned 2.5.1+cu124) → editable pip install of the repo.
# So this bootstrap skips the whole requirements.txt-split / kernel-compile /
# cstdint dance that FreeSplatter/VGGT-X/spirulae needed. If you came here from
# one of those, don't copy their bootstrap — this repo doesn't need it.
#
# PyTorch3D and the baseline packages (VGGT, MapAnything, Pi3, DA3) are NOT
# installed here. They're upstream-optional, only needed to run the comparison
# baselines, and dvlt's own inference doesn't import them. Add them later
# (cycle for the bake-off) via docs/INSTALL.md if/when we benchmark.
#
# Idempotent. Sentinel-gated. Safe to re-run on every pod start.

set -euo pipefail

# ─────────────────────────────────────────────────────────────
# 0. Config
# ─────────────────────────────────────────────────────────────
REPO_NAME="${REPO_NAME:-dvlt}"
ENV_NAME="${ENV_NAME:-dvlt}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"          # pyproject requires-python >= 3.11

# dvlt pins these exactly in pyproject. Install from the cu124 index so we get
# the CUDA build, not the default. The base image's system CUDA is 12.8, but
# torch pip wheels bundle their own runtime — only the driver matters, and the
# pod's driver (cu128-capable) is backward-compatible with cu124.
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu124}"

HF_REPO_ID="${HF_REPO_ID:-nvidia/dvlt}"           # NOT gated; non-commercial licence

BUILD_VERSION="${BUILD_VERSION:-v1}"

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
WORKSPACE="/workspace"
REPO_DIR="${WORKSPACE}/${REPO_NAME}"
ENV_DIR="${WORKSPACE}/envs/${ENV_NAME}"
WEIGHTS_DIR="${WORKSPACE}/weights/dvlt"
HF_CACHE_DIR="${WORKSPACE}/hf-cache"
TORCH_HOME_DIR="${WORKSPACE}/torch-hub"           # DINOv2 backbone caches here
OUTPUTS_DIR="${WORKSPACE}/outputs"

INSTALL_SENTINEL="${WORKSPACE}/.${ENV_NAME}-pip-installed-${BUILD_VERSION}"
WEIGHTS_SENTINEL="${WORKSPACE}/.${ENV_NAME}-weights-complete"
ACTIVATE_SCRIPT="${WORKSPACE}/activate.sh"

mkdir -p "${WORKSPACE}/envs" "${WEIGHTS_DIR}" "${HF_CACHE_DIR}" "${TORCH_HOME_DIR}" "${OUTPUTS_DIR}"

log()  { printf '\033[1;34m[bootstrap]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[bootstrap]\033[0m %s\n' "$*" >&2; }

# Phase flags (default: install everything except weights until cycle 2)
DO_INSTALL="${DVLT_INSTALL:-1}"
DO_DOWNLOAD_WEIGHTS="${DVLT_DOWNLOAD_WEIGHTS:-0}"

# ─────────────────────────────────────────────────────────────
# 1. System packages (ephemeral — re-run on every pod start, ~10s)
# dvlt has no compiled deps of its own. open3d + opencv + onnxruntime need a
# few shared libs (libGL, glib, gomp). ffmpeg so load_sequence can read videos.
# ─────────────────────────────────────────────────────────────
log "Installing system packages (ephemeral, fast)"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    git curl ca-certificates \
    ffmpeg \
    libgl1 libglib2.0-0 libgomp1 \
    tmux

# ─────────────────────────────────────────────────────────────
# 2. CUDA — base image's system install (only used if anything ever compiles;
#    dvlt doesn't, but keep CUDA_HOME sane for torch).
# ─────────────────────────────────────────────────────────────
SYSTEM_CUDA="/usr/local/cuda"
if [[ -d "${SYSTEM_CUDA}" && -x "${SYSTEM_CUDA}/bin/nvcc" ]]; then
    export CUDA_HOME="${SYSTEM_CUDA}"
    export PATH="${CUDA_HOME}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
    log "System CUDA: $(nvcc --version | grep release | awk '{print $5,$6}' | tr -d ',')"
else
    warn "No system CUDA at ${SYSTEM_CUDA} — fine for dvlt (no kernel build), torch uses its bundled runtime."
fi

# ─────────────────────────────────────────────────────────────
# 3. uv — persistent in /workspace
# ─────────────────────────────────────────────────────────────
UV_BIN="${WORKSPACE}/.local/bin/uv"
if [[ ! -x "${UV_BIN}" ]]; then
    log "Installing uv to ${WORKSPACE}/.local"
    UV_INSTALL_DIR="${WORKSPACE}/.local/bin" \
    XDG_DATA_HOME="${WORKSPACE}/.local/share" \
    UV_UNMANAGED_INSTALL="${WORKSPACE}/.local/bin" \
        bash -c 'curl -fsSL https://astral.sh/uv/install.sh | sh' 2>&1 | tail -5
    if [[ ! -x "${UV_BIN}" && -x "/root/.local/bin/uv" ]]; then
        mkdir -p "${WORKSPACE}/.local/bin"; cp "/root/.local/bin/uv" "${UV_BIN}"
    fi
    [[ -x "${UV_BIN}" ]] || { warn "uv install failed"; exit 1; }
fi
export PATH="${WORKSPACE}/.local/bin:${PATH}"
log "uv: $(uv --version)"

# ─────────────────────────────────────────────────────────────
# 4. venv — create once, lives on volume
# ─────────────────────────────────────────────────────────────
if [[ ! -d "${ENV_DIR}" || ! -x "${ENV_DIR}/bin/python" ]]; then
    log "Creating venv at ${ENV_DIR} (Python ${PYTHON_VERSION})"
    uv venv --python "${PYTHON_VERSION}" "${ENV_DIR}"
    # uv venvs ship without pip; some tools shell out to it. Defensive install.
    uv pip install --python "${ENV_DIR}/bin/python" pip >/dev/null 2>&1 || true
fi
# shellcheck source=/dev/null
source "${ENV_DIR}/bin/activate"
log "Python: $(python --version)  ($(which python))"

# ─────────────────────────────────────────────────────────────
# 5. Repo — clone once, pull on subsequent runs
# ─────────────────────────────────────────────────────────────
if [[ ! -d "${REPO_DIR}/.git" ]]; then
    log "Cloning repo to ${REPO_DIR}"
    : "${REPO_REMOTE:?REPO_REMOTE must be set, e.g. https://github.com/voxeloai/dvlt.git}"
    git clone "${REPO_REMOTE}" "${REPO_DIR}"
    cd "${REPO_DIR}"
    git checkout voxelo/main 2>/dev/null || git checkout -b voxelo/main origin/voxelo/main
else
    log "Pulling latest on voxelo/main"
    cd "${REPO_DIR}"
    git checkout voxelo/main
    git pull --ff-only origin voxelo/main || warn "git pull non-fast-forward; check manually"
fi

# ─────────────────────────────────────────────────────────────
# 6. Python deps — gated by sentinel. No kernels here. Order:
#    6a. torch 2.5.1 + torchvision 0.20.1 from cu124 index (pinned).
#    6b. editable install of dvlt[demos] — pulls all core + gradio deps.
#        torch pin is already satisfied so the resolver leaves it alone.
#    6c. hf_transfer (base image sets HF_HUB_ENABLE_HF_TRANSFER=1).
# ─────────────────────────────────────────────────────────────
if [[ "${DO_INSTALL}" = "1" && ! -f "${INSTALL_SENTINEL}" ]]; then
    log "Step 6a: torch ${TORCH_VERSION} + torchvision ${TORCHVISION_VERSION} (${TORCH_INDEX_URL##*/})"
    uv pip install \
        "torch==${TORCH_VERSION}" \
        "torchvision==${TORCHVISION_VERSION}" \
        --index-url "${TORCH_INDEX_URL}"

    log "Step 6a.5: build backends into the venv (so --no-build-isolation sdist builds work)"
    # With --no-build-isolation, sdist-only transitive deps build against the
    # venv's backends, not an isolated env. hydra-core pulls antlr4-python3-
    # runtime==4.9.3 (sdist, no wheel) which needs setuptools at build time.
    # Without these in the venv it dies: "No module named 'setuptools'".
    uv pip install setuptools wheel hatchling pathspec editables packaging

    log "Step 6b: editable install — dvlt[demos] (core + gradio extras)"
    # --no-build-isolation so the build uses the venv's torch (the cu124 pin we
    # just installed) and the backends from 6a.5, instead of an isolated env.
    cd "${REPO_DIR}"
    uv pip install --no-build-isolation -e ".[demos]"

    log "Step 6c: hf_transfer (HF_HUB_ENABLE_HF_TRANSFER=1 is set in base images)"
    uv pip install hf_transfer

    touch "${INSTALL_SENTINEL}"
    log "Install complete; sentinel: ${INSTALL_SENTINEL}"
elif [[ -f "${INSTALL_SENTINEL}" ]]; then
    log "Install sentinel exists; skipping pip install"
else
    log "DVLT_INSTALL=0; skipping install"
fi

# ─────────────────────────────────────────────────────────────
# 7. Model weights — sentinel-gated. Default OFF (cycle 2 turns it on).
#    nvidia/dvlt is ~117M params (<1 GB). Not gated. load_pretrained can also
#    pull from the hub directly, but pre-downloading to the volume makes the
#    pod work offline-ish and survives stop/start cleanly.
# ─────────────────────────────────────────────────────────────
if [[ "${DO_DOWNLOAD_WEIGHTS}" = "1" && ! -f "${WEIGHTS_SENTINEL}" ]]; then
    log "Downloading weights from HuggingFace: ${HF_REPO_ID} -> ${WEIGHTS_DIR}"
    HF_HOME="${HF_CACHE_DIR}" hf download "${HF_REPO_ID}" --local-dir "${WEIGHTS_DIR}"
    touch "${WEIGHTS_SENTINEL}"
    log "Weights downloaded; sentinel: ${WEIGHTS_SENTINEL}"
elif [[ -f "${WEIGHTS_SENTINEL}" ]]; then
    log "Weights sentinel exists; skipping download"
else
    log "DVLT_DOWNLOAD_WEIGHTS=0; skipping weights (cycle 2 owns this)"
fi

# ─────────────────────────────────────────────────────────────
# 8. Activation script — written/refreshed every run
# ─────────────────────────────────────────────────────────────
log "Writing ${ACTIVATE_SCRIPT}"
cat > "${ACTIVATE_SCRIPT}" <<EOF
# Source this after every pod start: \`source /workspace/activate.sh\`
export PATH="${WORKSPACE}/.local/bin:\${PATH}"
source ${ENV_DIR}/bin/activate
export HF_HOME=${HF_CACHE_DIR}
export TORCH_HOME=${TORCH_HOME_DIR}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [[ -x "${SYSTEM_CUDA}/bin/nvcc" ]]; then
  export CUDA_HOME=${SYSTEM_CUDA}
  export PATH="\${CUDA_HOME}/bin:\${PATH}"
  export LD_LIBRARY_PATH="\${CUDA_HOME}/lib64:\${LD_LIBRARY_PATH:-}"
fi
cd ${REPO_DIR}
EOF

log ""
log "Bootstrap complete. Run: source ${ACTIVATE_SCRIPT}"
log ""
log "Cycle 1 verification (env health):"
log "  python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.version.cuda)'"
log "  python -c 'from dvlt.model.dvlt.model import DVLT; print(\"dvlt import OK\")'"
log ""
log "Cycle 2 smoke (after DVLT_DOWNLOAD_WEIGHTS=1 re-run):"
log "  python scripts/smoke.py --input <scene_dir_or_video> --weights ${WEIGHTS_DIR}"
