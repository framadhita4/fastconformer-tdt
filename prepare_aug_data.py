"""Prepare MUSAN (SLR17) and RIR/Noise (SLR28) Lhotse manifests using official Lhotse recipes."""

import argparse
import os
from typing import Sequence

from fastconformer_tdt.augmentation.lhotse_aug import (
    prepare_musan_manifests,
    prepare_rir_manifests,
)


def _parse_parts(spec: str) -> Sequence[str]:
    return tuple(p.strip() for p in spec.split(",") if p.strip())


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download (optional) and prepare MUSAN (SLR17) / RIR (SLR28) manifests via Lhotse recipes."
    )
    p.add_argument("--musan_dir", type=str, default=None, help="Directory containing (or to download) MUSAN.")
    p.add_argument("--musan_parts", type=str, default="music,speech,noise")
    p.add_argument("--rir_dir", type=str, default=None, help="Directory containing (or to download) RIRS_NOISES.")
    p.add_argument("--rir_parts", type=str, default="real_rir,sim_rir,point_noise,iso_noise")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory for prepared JSONL.gz manifests.")
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--download", action="store_true", help="Download archives via Lhotse recipes before preparing.")
    args = p.parse_args()

    if not args.musan_dir and not args.rir_dir:
        p.error("Provide at least one of --musan_dir or --rir_dir.")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.musan_dir:
        musan_out = os.path.join(args.output_dir, "musan")
        res = prepare_musan_manifests(
            musan_dir=args.musan_dir,
            output_dir=musan_out,
            download=args.download,
            parts=_parse_parts(args.musan_parts),
            sample_rate=args.sample_rate,
        )
        print(f"[MUSAN] Saved {res['num_cuts']} cuts -> {res['musan_cuts_path']}")

    if args.rir_dir:
        rir_out = os.path.join(args.output_dir, "rir_noise")
        res = prepare_rir_manifests(
            rir_dir=args.rir_dir,
            output_dir=rir_out,
            download=args.download,
            parts=_parse_parts(args.rir_parts),
            sample_rate=args.sample_rate,
        )
        if "rir_recordings_path" in res:
            print(f"[RIR] Saved {res['num_rirs']} RIR recordings -> {res['rir_recordings_path']}")
        if "rir_noise_cuts_path" in res:
            print(f"[RIR-Noise] Saved {res['num_noise_cuts']} noise cuts -> {res['rir_noise_cuts_path']}")


if __name__ == "__main__":
    main()
