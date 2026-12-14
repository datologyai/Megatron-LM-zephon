# Copyright (c) 2026, DatologyAI. All rights reserved.

"""Pretrain Megatron GPT with an opt-in Zephon training dataloader."""

# Zephon's process runner spawns its workers, and spawned processes re-import
# this script as __mp_main__. Keep module-level imports light so each worker
# doesn't import all of Megatron: with eight ranks per node that is dozens of
# concurrent imports, and it delays the first batch by minutes.
import argparse


def add_zephon_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add arguments owned by the Zephon integration."""

    import pretrain_gpt as gpt

    group = parser.add_argument_group(title="Zephon dataloader")
    group.add_argument("--zephon-data-config", required=True, help="Zephon TOML data recipe")
    group.add_argument(
        "--zephon-canonical-replicas",
        type=int,
        default=None,
        help="Stable logical data-lane count used across elastic resumes",
    )
    group.add_argument(
        "--zephon-aggregate-dir",
        default=None,
        help="Shared directory used to aggregate Zephon checkpoint state instead of a store",
    )
    group.add_argument(
        "--zephon-aggregate-store",
        default=None,
        help="Key-value store URI used to aggregate Zephon checkpoint state; distributed "
        "runs default to torchrun's TCPStore (torch://) when no aggregate directory is set",
    )
    group.add_argument(
        "--zephon-run-id", default=None, help="Stable identity for the Zephon data stream"
    )
    if gpt.has_nvidia_modelopt:
        parser = gpt.add_modelopt_args(parser)
    return parser


def main() -> None:
    """Parse Megatron and Zephon arguments, then run GPT pretraining."""

    from functools import partial

    import pretrain_gpt as gpt
    from megatron.core.enums import ModelType
    from megatron.training import inprocess_restart, pretrain
    from megatron.training.argument_utils import (
        gpt_config_from_args,
        gpt_data_config_from_args,
        pretrain_cfg_container_from_args,
    )
    from megatron.training.arguments import parse_and_validate_args
    from megatron.training.datasets.zephon_dataloader import (
        zephon_train_valid_test_datasets_provider,
    )
    from megatron.training.global_vars import set_run_config
    from megatron.training.losses import build_loss_func

    wrapped_pretrain, store = inprocess_restart.maybe_wrap_for_inprocess_restart(pretrain)
    args = parse_and_validate_args(
        extra_args_provider=add_zephon_args,
        args_defaults={
            "tokenizer_type": "HuggingFaceTokenizer",
            "dataloader_type": "external",
            "create_attention_mask_in_dataloader": False,
        },
    )
    # Zephon does not emit explicit attention_mask tensors; force the flag off
    # because validate_args() only applies args_defaults when an arg is None.
    args.create_attention_mask_in_dataloader = False
    model_cfg = gpt_config_from_args(args, vocab_size_from_tokenizer=True)
    full_config = pretrain_cfg_container_from_args(
        args, model_cfg, data_cfg=gpt_data_config_from_args(args)
    )
    if gpt.has_nvidia_modelopt and gpt.should_use_modelopt_config(args):
        gpt.apply_modelopt_model_config(full_config.model, args)
        full_config.distillation = gpt.distillation_config_from_args(args, full_config.model)
    # pretrain() finalizes the registered config and initializes the tokenizer
    # and other runtime services, including binding the model vocabulary.
    set_run_config(full_config)
    wrapped_pretrain(
        full_config,
        zephon_train_valid_test_datasets_provider,
        ModelType.encoder_or_decoder,
        partial(gpt.forward_step, loss_func=build_loss_func(full_config)),
        store=store,
    )


if __name__ == "__main__":
    main()
