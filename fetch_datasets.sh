#!/bin/bash
# Downloads the SV MaskFormer datasets from the CMU T3 into the working folder, keeping the remote folder structure:
#   <base dir>/training_datasets/<dataset>/parquet/{train,val,test}/*.parquet   (read by configs/sv/*_falcon.yaml)
#   <base dir>/training_datasets/<dataset>/*.root, logs/                        (the ntuples the parquet files come from)
#
# Usage: ./fetch_datasets.sh [--parquet-only] [base dir]      (base dir: ./data by default)
#   --parquet-only   skip the ROOT ntuples and their logs: 1.9 GB instead of 14 GB, all a training needs
# A file already present with the size of the remote one is skipped, so an interrupted download can be rerun.

PARQUET_ONLY=0
if [ "$1" = "--parquet-only" ]; then
    PARQUET_ONLY=1
    shift
fi
BASE_DIR=${1:-$(pwd)/data}
echo "Base directory: $BASE_DIR"

xrootd_host=root://cmsdata.phys.cmu.edu/
remote_dir=/store/user/mmarcheg/BTV/sv_reconstruction/training_datasets
local_dir=$BASE_DIR/$(basename $remote_dir)

# XRootD does not expand wildcards, so the tree is listed with xrdfs: "<mode> <owner> <group> <size> <date> <time> <path>"
# per entry, directories with a mode starting with d.
listing=$(xrdfs $xrootd_host ls -l -R $remote_dir | awk '$1 ~ /^-/ {print $4, $NF}')
if [ $PARQUET_ONLY -eq 1 ]; then
    listing=$(echo "$listing" | grep '/parquet/')
fi
if [ -z "$listing" ]; then
    echo "ERROR: cannot list $xrootd_host$remote_dir (or it has no files)" >&2
    exit 1
fi
echo "$(echo "$listing" | wc -l) files, $(echo "$listing" | awk '{s += $1} END {printf "%.1f GB", s / 1e9}') in $xrootd_host$remote_dir"

# Files to download: those missing locally or with a different size, as "<remote path> <local folder>"
todo=$(echo "$listing" | while read -r size path; do
    target=$local_dir${path#$remote_dir}
    if [ ! -f "$target" ] || [ "$(stat -c %s "$target")" != "$size" ]; then
        echo "$path $(dirname "$target")"
    fi
done)
if [ -z "$todo" ]; then
    echo "Nothing to download: $local_dir is up to date"
    exit 0
fi
echo "Downloading $(echo "$todo" | wc -l) files..."

# One xrdcp per folder (8 files at a time): with several sources xrdcp writes them all into one target folder
status=0
for dir in $(echo "$todo" | awk '{print $2}' | sort -u); do
    files=$(echo "$todo" | awk -v dir="$dir" '$2 == dir {print $1}')
    mkdir -p $dir
    if xrdcp -f -N --parallel 8 $(printf "${xrootd_host}%s " $files) $dir/; then
        echo "  $(echo "$files" | wc -l) files -> $dir"
    else
        echo "ERROR: download into $dir failed" >&2
        status=1
    fi
done

exit $status
