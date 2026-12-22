#!/usr/bin/env bash
# Download a Hugging Face model and publish it as an OCI image using oras.
# Files land at the root of the image. No Docker/Podman daemon is needed.
#
# Usage:
#   ./build-model-oci.sh RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic quay.io/trevorroyer/model-images:gemma-4-26b-a4b-it-fp8-dynamic
#   OCI_LAYOUT=1 ./build-model-oci.sh RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic ./oci-layout:fp8     # local test, no registry
#
# Environment:
#   REVISION     branch, tag or commit (default: main; resolved to a commit)
#   WORKDIR      scratch space (default: ./work)
#   ARCH         image platform architecture (default: amd64)
#   HF_TOKEN     optional, for higher rate limits or gated repos
#   PLAIN_HTTP=1 for an insecure local registry
set -euo pipefail

die() { echo "error: $*" >&2; exit 1; }
log() { echo "==> $*" >&2; }

MODEL_ID="${1:-}"
TARGET="${2:-}"
[[ -n "$MODEL_ID" && -n "$TARGET" ]] || die "usage: $0 <model-id> <registry/repository:tag>"
REVISION="${REVISION:-main}"
WORKDIR="${WORKDIR:-./work}"
ARCH="${ARCH:-amd64}"

for cmd in hf oras curl python3 sha256sum; do
  command -v "$cmd" >/dev/null || die "missing dependency: $cmd"
done
TAR=tar
command -v gtar >/dev/null && TAR=gtar
"$TAR" --version | grep -q 'GNU tar' || die "GNU tar is required (macOS: brew install gnu-tar)"

# Pin the revision so the image records exactly what it contains.
log "Resolving $MODEL_ID@$REVISION"
auth=()
[[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
COMMIT=$(curl -fsSL ${auth[@]+"${auth[@]}"} \
  "https://huggingface.co/api/models/$MODEL_ID/revision/$REVISION" |
  python3 -c 'import json,sys; print(json.load(sys.stdin)["sha"])')

SRC="$WORKDIR/${MODEL_ID//\//--}/$COMMIT"
LAYERS="$WORKDIR/layers/${MODEL_ID//\//--}/$COMMIT"
mkdir -p "$SRC" "$LAYERS"

log "Downloading commit $COMMIT (resumes if interrupted)"
hf download "$MODEL_ID" --revision "$COMMIT" --local-dir "$SRC"

# Reproducible, uncompressed tar: same input gives the same digest, so
# re-pushes skip unchanged layers. Weights barely compress anyway.
make_layer() {  # <output.tar> <file relative to SRC>...
  local out="$1"; shift
  "$TAR" -C "$SRC" --create --file "$out" \
    --format=gnu --sort=name --mtime='UTC 1970-01-01' \
    --owner=0 --group=0 --numeric-owner --mode='u=rwX,go=rX' \
    -- "$@"
}

cd_src_list() { (cd "$SRC" && find . -path ./.cache -prune -o -type f "$@" -print | sed 's|^\./||' | LC_ALL=C sort); }

rm -f "$LAYERS"/*.tar
log "Packing layers"

# One layer for all the small metadata files (config, tokenizer, templates...).
meta=()
while IFS= read -r f; do meta+=("$f"); done < <(cd_src_list ! -name '*.safetensors')
(( ${#meta[@]} )) && make_layer "$LAYERS/000-metadata.tar" "${meta[@]}"

# One layer per weight shard, so pulls run in parallel and retries are cheap.
weights=()
while IFS= read -r f; do weights+=("$f"); done < <(cd_src_list -name '*.safetensors')
(( ${#weights[@]} )) || die "no .safetensors files found in $SRC"
i=1
for f in "${weights[@]}"; do
  log "  $f"
  make_layer "$LAYERS/$(printf '%03d' "$i")-weights.tar" "$f"
  i=$((i + 1))
done

# Image config. For uncompressed layers, diff_id equals the layer digest.
log "Writing image config"
diff_ids=""
layer_args=()
for t in "$LAYERS"/*.tar; do
  digest=$(sha256sum "$t" | cut -d' ' -f1)
  diff_ids+="${diff_ids:+,}\"sha256:$digest\""
  layer_args+=("$(basename "$t"):application/vnd.oci.image.layer.v1.tar")
done

cat > "$LAYERS/config.json" <<EOF
{
  "architecture": "$ARCH",
  "os": "linux",
  "config": {
    "Labels": {
      "org.opencontainers.image.source": "https://huggingface.co/$MODEL_ID",
      "org.opencontainers.image.revision": "$COMMIT"
    }
  },
  "rootfs": { "type": "layers", "diff_ids": [$diff_ids] }
}
EOF

flags=()
[[ "${PLAIN_HTTP:-0}" == 1 ]] && flags+=(--plain-http)
if [[ "${OCI_LAYOUT:-0}" == 1 ]]; then
  flags+=(--oci-layout)
  # Make the layout path absolute, because we push from inside $LAYERS.
  [[ "$TARGET" == /* ]] || TARGET="$PWD/$TARGET"
fi

log "Pushing to $TARGET"
(
  cd "$LAYERS"
  oras push ${flags[@]+"${flags[@]}"} \
    --image-spec v1.0 \
    --config config.json:application/vnd.oci.image.config.v1+json \
    --annotation "org.opencontainers.image.source=https://huggingface.co/$MODEL_ID" \
    --annotation "org.opencontainers.image.revision=$COMMIT" \
    --annotation "org.opencontainers.image.licenses=Apache-2.0" \
    "$TARGET" "${layer_args[@]}"
)

log "Done. Layer tarballs are in $LAYERS (safe to delete)."
