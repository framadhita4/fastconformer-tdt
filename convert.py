"""Convert a FastConformer-TDT PyTorch checkpoint (.pt) to .safetensors."""

import argparse
import os
from typing import Dict

import torch


def convert_checkpoint_to_safetensors(
    ckpt_path: str,
    output_path: str,
    dtype: str = "fp32",
) -> str:
    """Load model state_dict from `.pt` checkpoint and save as `.safetensors`."""
    from safetensors.torch import save_file

    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if dtype not in dtype_map:
        raise ValueError(f"Unsupported dtype={dtype!r}; expected 'fp32', 'fp16', or 'bf16'.")
    target_dtype = dtype_map[dtype]

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt.get("model", ckpt.get("state_dict", ckpt)))
    out_tensors: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if not isinstance(v, torch.Tensor):
            continue
        clean_k = k.removeprefix("_orig_mod.").removeprefix("module.")
        tensor = v.detach().cpu().contiguous()
        if tensor.is_floating_point():
            tensor = tensor.to(dtype=target_dtype)
        out_tensors[clean_k] = tensor

    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    save_file(out_tensors, output_path)
    return output_path


def main() -> None:
    p = argparse.ArgumentParser(description="Convert FastConformer-TDT .pt checkpoint to .safetensors")
    p.add_argument("--ckpt", required=True, help="Input .pt checkpoint path")
    p.add_argument("--output", required=True, help="Output .safetensors path")
    p.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32")
    args = p.parse_args()
    out = convert_checkpoint_to_safetensors(args.ckpt, args.output, dtype=args.dtype)
    print(f"Saved {out} ({args.dtype})")


if __name__ == "__main__":
    main()
