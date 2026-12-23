"""Internal CLI entrypoint for `pipe:` Hugging Face Shar streaming."""

import argparse
from typing import Optional, Sequence

from fastconformer_tdt.data.lhotse.hf_cache import _stream_hf_url_to_stdout


def main(argv: Optional[Sequence[str]] = None) -> None:
    """Parse HF Shar streaming flags and pipe resolved shard bytes to stdout."""
    parser = argparse.ArgumentParser(description="Internal HF streaming helper for Lhotse Shar.")
    parser.add_argument("--hf-repo", default=None, help="Optional HF dataset repo id.")
    parser.add_argument("--hf-file", default=None, help="Optional HF file path in repo.")
    parser.add_argument("--hf-revision", default="main", help="Optional HF revision.")
    parser.add_argument("--stream-hf-url", required=True, help="Resolve URL to stream to stdout.")
    args = parser.parse_args(argv)
    _stream_hf_url_to_stdout(
        args.stream_hf_url,
        hf_repo=args.hf_repo,
        hf_file=args.hf_file,
        hf_revision=args.hf_revision,
    )
