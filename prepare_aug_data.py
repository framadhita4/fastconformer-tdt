"""Prepare MUSAN (SLR17) and RIR/Noise (SLR28) Lhotse manifests or Shar shards."""

import argparse
import os
from typing import Sequence

from fastconformer_tdt.augmentation.lhotse_aug import (
    export_cutset_to_shar,
    load_lhotse_noise_cuts,
    load_lhotse_rir_recordings,
    prepare_musan_manifests,
    prepare_rir_manifests,
)
from fastconformer_tdt.data.lhotse.common import _require_lhotse


def _parse_parts(spec: str) -> Sequence[str]:
    return tuple(p.strip() for p in spec.split(",") if p.strip())


def main() -> None:
    p = argparse.ArgumentParser(
        description="Download (optional) and prepare MUSAN (SLR17) / RIR (SLR28) manifests or Lhotse Shar shards."
    )
    p.add_argument("--musan_dir", type=str, default=None, help="Directory containing (or to download) MUSAN.")
    p.add_argument("--musan_parts", type=str, default="music,speech,noise")
    p.add_argument("--musan_manifest", type=str, default=None, help="Existing MUSAN CutSet manifest (.jsonl.gz) to export to Shar.")
    p.add_argument("--rir_dir", type=str, default=None, help="Directory containing (or to download) RIRS_NOISES.")
    p.add_argument("--rir_parts", type=str, default="real_rir,sim_rir,point_noise,iso_noise")
    p.add_argument("--rir_manifest", type=str, default=None, help="Existing RIR RecordingSet/CutSet manifest (.jsonl.gz) to export to Shar.")
    p.add_argument("--rir_noise_manifest", type=str, default=None, help="Existing RIR noise CutSet manifest (.jsonl.gz) to export to Shar.")
    p.add_argument("--output_dir", type=str, required=True, help="Output directory for prepared manifests/Shar shards.")
    p.add_argument("--sample_rate", type=int, default=16000)
    p.add_argument("--download", action="store_true", help="Download archives via Lhotse recipes before preparing.")
    p.add_argument("--to_shar", action="store_true", help="Export prepared datasets to Lhotse Shar shards for low-RAM streaming.")
    p.add_argument("--shar_shard_size", type=int, default=500, help="Number of cuts per Shar tar shard.")
    p.add_argument("--shar_format", choices=["flac", "wav", "ogg"], default="flac", help="Audio codec inside Shar tar shards.")
    p.add_argument(
        "--musan_chunk_sec",
        type=float,
        default=30.0,
        help="Window length (sec) to split long noise/music cuts when exporting to Shar (0 disables).",
    )
    args = p.parse_args()

    if not any((args.musan_dir, args.musan_manifest, args.rir_dir, args.rir_manifest, args.rir_noise_manifest)):
        p.error("Provide at least one of --musan_dir, --musan_manifest, --rir_dir, --rir_manifest, or --rir_noise_manifest.")

    os.makedirs(args.output_dir, exist_ok=True)
    chunk_sec = args.musan_chunk_sec if args.musan_chunk_sec and args.musan_chunk_sec > 0 else None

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
        if args.to_shar:
            shar_dir = os.path.join(args.output_dir, "musan_shar")
            info = export_cutset_to_shar(
                res["musan_cuts_path"],
                shar_dir,
                shard_size=args.shar_shard_size,
                audio_format=args.shar_format,
                sample_rate=args.sample_rate,
                chunk_sec=chunk_sec,
            )
            print(f"[MUSAN Shar] Saved {info['num_cuts']} cuts -> {info['output_dir']}")
    elif args.musan_manifest:
        shar_dir = os.path.join(args.output_dir, "musan_shar")
        cuts = load_lhotse_noise_cuts(args.musan_manifest, sample_rate=args.sample_rate)
        info = export_cutset_to_shar(
            cuts,
            shar_dir,
            shard_size=args.shar_shard_size,
            audio_format=args.shar_format,
            sample_rate=args.sample_rate,
            chunk_sec=chunk_sec,
        )
        print(f"[MUSAN Shar] Saved {info['num_cuts']} cuts -> {info['output_dir']}")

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
            if args.to_shar:
                lhotse, _ = _require_lhotse()
                rir_recs = load_lhotse_rir_recordings(res["rir_recordings_path"], sample_rate=args.sample_rate)
                rir_cs = lhotse.CutSet.from_manifests(recordings=rir_recs)
                shar_dir = os.path.join(args.output_dir, "rir_shar")
                info = export_cutset_to_shar(
                    rir_cs,
                    shar_dir,
                    shard_size=args.shar_shard_size,
                    audio_format=args.shar_format,
                    sample_rate=args.sample_rate,
                    chunk_sec=None,
                )
                print(f"[RIR Shar] Saved {info['num_cuts']} RIR cuts -> {info['output_dir']}")
        if "rir_noise_cuts_path" in res:
            print(f"[RIR-Noise] Saved {res['num_noise_cuts']} noise cuts -> {res['rir_noise_cuts_path']}")
            if args.to_shar:
                shar_dir = os.path.join(args.output_dir, "rir_noise_shar")
                info = export_cutset_to_shar(
                    res["rir_noise_cuts_path"],
                    shar_dir,
                    shard_size=args.shar_shard_size,
                    audio_format=args.shar_format,
                    sample_rate=args.sample_rate,
                    chunk_sec=chunk_sec,
                )
                print(f"[RIR-Noise Shar] Saved {info['num_cuts']} cuts -> {info['output_dir']}")
    else:
        if args.rir_manifest:
            lhotse, _ = _require_lhotse()
            rir_recs = load_lhotse_rir_recordings(args.rir_manifest, sample_rate=args.sample_rate)
            rir_cs = lhotse.CutSet.from_manifests(recordings=rir_recs)
            shar_dir = os.path.join(args.output_dir, "rir_shar")
            info = export_cutset_to_shar(
                rir_cs,
                shar_dir,
                shard_size=args.shar_shard_size,
                audio_format=args.shar_format,
                sample_rate=args.sample_rate,
                chunk_sec=None,
            )
            print(f"[RIR Shar] Saved {info['num_cuts']} RIR cuts -> {info['output_dir']}")
        if args.rir_noise_manifest:
            shar_dir = os.path.join(args.output_dir, "rir_noise_shar")
            noise_cs = load_lhotse_noise_cuts(args.rir_noise_manifest, sample_rate=args.sample_rate)
            info = export_cutset_to_shar(
                noise_cs,
                shar_dir,
                shard_size=args.shar_shard_size,
                audio_format=args.shar_format,
                sample_rate=args.sample_rate,
                chunk_sec=chunk_sec,
            )
            print(f"[RIR-Noise Shar] Saved {info['num_cuts']} cuts -> {info['output_dir']}")


if __name__ == "__main__":
    main()
