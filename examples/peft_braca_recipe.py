"""Translate a saved one-matrix plan into a PEFT adapter configuration.

Pass the name of a supported linear module. The caller prepares and freezes
the base separately. PEFT's rank setting does not implement packed storage.
"""
import argparse
import json
from pathlib import Path


def lora_config(plan, module, *, alpha):
    rank = plan["adapter_rank"]
    if rank == 0:
        return None

    from peft import LoraConfig

    return LoraConfig(r=rank, lora_alpha=alpha, target_modules=[module], bias="none")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("module")
    parser.add_argument("--alpha", type=int, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    config = lora_config(plan, args.module, alpha=args.alpha)
    print({"base_rank": plan["base_rank"], "base_bits": plan["base_bits"],
           "adapter_bits_target": plan["adapter_bits"],
           "peft_config": None if config is None else config.to_dict()})


if __name__ == "__main__":
    main()
