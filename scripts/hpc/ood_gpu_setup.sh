#!/bin/bash
# Make the GPU usable inside an Open OnDemand "Code Server" container that has the device
# (/dev/nvidia0) but none of NVIDIA's user-space libraries: no libcuda for torch, no Vulkan
# driver for the simulator. Everything goes under ~/.local/ood-gpu; no root needed.
#
#   bash scripts/hpc/ood_gpu_setup.sh          # once per driver version (~5 min, ~1 GB)
#   source ~/.local/ood-gpu/env.sh             # in every new terminal, before training
#
# 1. NVIDIA's driver package for the host's exact driver version (it must match the kernel
#    module), unpacked with --extract-only: libcuda, the Vulkan driver (libGLX_nvidia), etc.
# 2. The Vulkan loader and the X11 client libraries the NVIDIA library links against, from
#    conda-forge via a standalone micromamba.
# 3. One folder of symlinks for LD_LIBRARY_PATH, and a Vulkan ICD file naming the driver.
set -euo pipefail

ROOT=$HOME/.local/ood-gpu
mkdir -p "$ROOT"
[ -e /dev/nvidia0 ] || { echo "no /dev/nvidia0: this session has no GPU" >&2; exit 1; }
VER=$(grep -oE '[0-9]{3}\.[0-9]+(\.[0-9]+)?' /proc/driver/nvidia/version | head -1)
echo "host NVIDIA driver: $VER"
DRV=$ROOT/nvidia-$VER
LIB=$ROOT/lib-$VER
PY=$(command -v python3 || true)
[ -n "$PY" ] || PY=$(uv python find 2>/dev/null || true)
[ -n "$PY" ] || { echo "need python3 (or uv) to unpack micromamba" >&2; exit 1; }

# 1. driver libraries
if [ ! -e "$DRV/.complete" ]; then  # a marker, so an interrupted unpack is redone
    url=https://us.download.nvidia.com/XFree86/Linux-x86_64/$VER/NVIDIA-Linux-x86_64-$VER.run
    echo "downloading $url (~450 MB)"
    curl -fL --retry 3 -o "$ROOT/driver.run" "$url"
    rm -rf "$DRV"
    sh "$ROOT/driver.run" --extract-only --target "$DRV"
    rm -f "$ROOT/driver.run"
    touch "$DRV/.complete"
fi

# 2. Vulkan loader + X11 libraries
if [ ! -x "$ROOT/micromamba" ]; then
    rm -f "$ROOT/micromamba"
    curl -fsSL -o "$ROOT/micromamba.tar.bz2" https://micro.mamba.pm/api/micromamba/linux-64/latest
    "$PY" - "$ROOT" <<'EOF'
import sys, tarfile, os
root = sys.argv[1]
with tarfile.open(os.path.join(root, "micromamba.tar.bz2")) as t:
    member = t.getmember("bin/micromamba")
    member.name = "micromamba"
    t.extract(member, root)
EOF
    rm -f "$ROOT/micromamba.tar.bz2"
    chmod +x "$ROOT/micromamba"
fi
if [ ! -e "$ROOT/vkenv/.complete" ]; then
    rm -rf "$ROOT/vkenv"
    MAMBA_ROOT_PREFIX=$ROOT/mamba "$ROOT/micromamba" create -y -q -p "$ROOT/vkenv" \
        -c conda-forge libvulkan-loader xorg-libx11 xorg-libxext libglvnd
    touch "$ROOT/vkenv/.complete"
fi

# 3. one library folder, the ICD file, the environment
rm -rf "$LIB"
mkdir -p "$LIB"
for f in "$DRV"/lib*.so."$VER"; do
    name=$(basename "$f")
    base=${name%."$VER"}
    ln -sf "$f" "$LIB/$name"
    for alias in "$base" "$base.0" "$base.1"; do ln -sf "$f" "$LIB/$alias"; done
done
for pattern in 'libvulkan.so*' 'libX11.so*' 'libX11-xcb.so*' 'libXext.so*' 'libxcb.so*' \
               'libXau.so*' 'libXdmcp.so*' 'libGLdispatch.so*'; do
    for f in "$ROOT"/vkenv/lib/$pattern; do [ -e "$f" ] && ln -sf "$f" "$LIB/"; done
done
cat > "$ROOT/nvidia_icd.json" <<EOF
{"file_format_version": "1.0.1",
 "ICD": {"library_path": "$LIB/libGLX_nvidia.so.0", "api_version": "1.4.0"}}
EOF
cat > "$ROOT/env.sh" <<EOF
# NVIDIA $VER user-space libraries for this container (scripts/hpc/ood_gpu_setup.sh)
export LD_LIBRARY_PATH=$LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}
export VK_DRIVER_FILES=$ROOT/nvidia_icd.json
export VK_ICD_FILENAMES=$ROOT/nvidia_icd.json
EOF

echo "libraries still missing for the Vulkan driver (should be none):"
LD_LIBRARY_PATH=$LIB ldd "$LIB/libGLX_nvidia.so.0" | grep "not found" || echo "  none"
echo
echo "done. In each terminal:  source $ROOT/env.sh"
