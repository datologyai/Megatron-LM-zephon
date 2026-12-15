# Copyright (c) 2026, DatologyAI. All rights reserved.

import pickle
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from zephon import SampleBatch, SampleMeta, SampleRecord
from zephon.io import StoreOptions

from megatron.training.checkpointing import maybe_save_dataloader_state
from megatron.training.datasets.zephon_dataloader import (
    TOKENS_FIELD,
    MegatronZephonDataLoader,
    ZephonDataConfig,
    ZephonSource,
    _build_zephon_runtime_options,
    _validate_zephon_launch,
    _zephon_tokenizer_id_from_args,
    apply_zephon_runtime_overrides,
    load_zephon_data_config,
    zephon_train_valid_test_datasets_provider,
)
from megatron.training.state import TrainState
from megatron.training.training import build_train_valid_test_data_iterators


@pytest.fixture(autouse=True)
def resume_train_state(monkeypatch):
    state = TrainState(iteration=7)
    monkeypatch.setattr("megatron.training.global_vars._GLOBAL_TRAIN_STATE", state)
    return state


def test_load_zephon_data_config(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    config = load_zephon_data_config(repo_root / "examples/zephon/local_jsonl.toml")

    assert [(source.name, source.fmt, source.weight) for source in config.sources] == [
        ("prose", "jsonl", 3.0),
        ("code", "jsonl", 1.0),
    ]
    assert config.sources[0].path == str(repo_root / "tests/assets/zephon_mixture/prose")
    assert config.chunk_size == 4
    defaults = ZephonDataConfig(sources=())
    assert defaults.chunk_size == 16_384
    assert defaults.token_estimation is None
    assert defaults.tokenize_special_tokens == "bos_eos"
    assert (
        defaults.fetch_parallelism,
        defaults.tokenize_parallelism,
        defaults.pack_parallelism,
    ) == (2, 3, 1)

    invalid_recipes = {
        "duplicate.toml": (
            """
[[sources]]
name = "same"
path = "one"

[[sources]]
name = "same"
path = "two"
""",
            "names must be unique",
        ),
        "unknown.toml": (
            """
unexpected = true

[[sources]]
name = "data"
path = "data"
""",
            "Unknown Zephon data recipe keys",
        ),
        "unknown-source-field.toml": (
            """
[[sources]]
name = "data"
path = "data"
wieght = 9.0
""",
            "Unknown Zephon source fields: wieght",
        ),
        "special-tokens.toml": (
            """
tokenize_special_tokens = "bos-eos"

[[sources]]
name = "data"
path = "data"
""",
            "tokenize_special_tokens must be one of",
        ),
        "nan-weight.toml": (
            """
[[sources]]
name = "data"
path = "data"
weight = nan
""",
            "weights must all be finite",
        ),
        "infinite-weight.toml": (
            """
[[sources]]
name = "data"
path = "data"
weight = inf
""",
            "weights must all be finite",
        ),
    }
    for filename, (contents, message) in invalid_recipes.items():
        recipe = tmp_path / filename
        recipe.write_text(contents)
        with pytest.raises(ValueError, match=message):
            load_zephon_data_config(recipe)


def test_load_zephon_data_config_normalizes_explicitly_disabled_block_shuffle(
    tmp_path: Path,
) -> None:
    recipe = tmp_path / "no-block-shuffle.toml"
    recipe.write_text("""
shuffle_block_size = "none"

[[sources]]
name = "data"
path = "data"
""")

    assert load_zephon_data_config(recipe).shuffle_block_size is None


def test_runtime_values_override_reusable_recipe() -> None:
    repo_root = Path(__file__).resolve().parents[3]
    config = load_zephon_data_config(repo_root / "examples/zephon/elastic_local_jsonl.toml")
    args = SimpleNamespace(
        zephon_canonical_replicas=4,
        zephon_aggregate_dir="/shared/aggregate",
        zephon_aggregate_store=None,
        zephon_run_id="example-run",
    )

    updated = apply_zephon_runtime_overrides(config, args)

    assert config.canonical_replicas == 2
    assert config.aggregate_dir is None
    assert config.run_id is None
    assert updated.canonical_replicas == 4
    assert updated.aggregate_dir == "/shared/aggregate"
    assert updated.run_id == "example-run"


@pytest.mark.parametrize(
    ("recipe", "aggregate_dir", "aggregate_store", "expected"),
    [
        ({"aggregate_dir": "/recipe"}, None, "torch://host:1", (None, "torch://host:1")),
        ({"aggregate_store": "torch://"}, "/launch", None, ("/launch", None)),
        ({"aggregate_store": "torch://"}, None, None, (None, "torch://")),
    ],
)
def test_launch_aggregation_target_replaces_recipe_target(
    recipe: dict, aggregate_dir: str | None, aggregate_store: str | None, expected: tuple
) -> None:
    config = ZephonDataConfig(sources=(), **recipe)
    args = SimpleNamespace(
        zephon_canonical_replicas=None,
        zephon_aggregate_dir=aggregate_dir,
        zephon_aggregate_store=aggregate_store,
        zephon_run_id=None,
    )

    updated = apply_zephon_runtime_overrides(config, args)

    assert (updated.aggregate_dir, updated.aggregate_store) == expected


def test_launch_rejects_two_aggregation_targets() -> None:
    args = SimpleNamespace(
        zephon_canonical_replicas=None,
        zephon_aggregate_dir="/launch",
        zephon_aggregate_store="torch://",
        zephon_run_id=None,
    )

    with pytest.raises(ValueError, match="at most one"):
        apply_zephon_runtime_overrides(ZephonDataConfig(sources=()), args)


def test_recipe_rejects_two_aggregation_targets(tmp_path: Path) -> None:
    recipe = tmp_path / "recipe.toml"
    recipe.write_text(
        'aggregate_dir = "aggregate"\naggregate_store = "torch://"\n'
        '[[sources]]\nname = "source"\npath = "data"\n'
    )

    with pytest.raises(ValueError, match="at most one"):
        load_zephon_data_config(recipe)


@pytest.mark.parametrize("eos_token_id", [0, 7])
@pytest.mark.parametrize("eod_mask_loss", [False, True])
@pytest.mark.parametrize("reset_position_ids", [False, True])
@pytest.mark.parametrize("return_cu_seqlens", [False, True])
@pytest.mark.filterwarnings("error:eos_token_id is ignored")
def test_zephon_loader_maps_batches_to_megatron_schema(
    eos_token_id: int, eod_mask_loss: bool, reset_position_ids: bool, return_cu_seqlens: bool
) -> None:
    tokens = [[1, 10, eos_token_id, 1, 20, eos_token_id], [1, 30, 31, eos_token_id, 1, 40]]
    positions = [[0, 1, 2, 0, 1, 2], [0, 1, 2, 3, 0, 1]]
    sample_batch = SampleBatch(
        records=tuple(
            SampleRecord(
                meta=SampleMeta(sample_id=(0, 0, i), lane_id=0, chunk_id=0),
                payload={TOKENS_FIELD: token_row, "positions": position_row},
            )
            for i, (token_row, position_row) in enumerate(zip(tokens, positions))
        )
    )
    loader = MegatronZephonDataLoader.__new__(MegatronZephonDataLoader)
    loader._iterator = iter([sample_batch])
    loader._eos_token_id = eos_token_id
    loader._reset_position_ids = reset_position_ids
    loader._eos_mask_loss = eod_mask_loss
    loader._return_cu_seqlens = return_cu_seqlens

    batch = next(loader)

    expected_keys = {"tokens", "labels", "loss_mask", "position_ids"}
    if return_cu_seqlens:
        expected_keys.update(("cu_seqlens", "max_seqlen"))
        assert torch.equal(batch["cu_seqlens"], torch.tensor([[0, 3, 5], [0, 4, 5]]))
        assert torch.equal(batch["max_seqlen"], torch.tensor([3, 4]))
    assert set(batch) == expected_keys
    assert torch.equal(batch["tokens"], torch.tensor(tokens)[:, :-1])
    boundary_label = -100 if eod_mask_loss else 1
    assert torch.equal(
        batch["labels"],
        torch.tensor(
            [
                [10, eos_token_id, boundary_label, 20, eos_token_id],
                [30, 31, eos_token_id, boundary_label, 40],
            ]
        ),
    )
    boundary_loss = 0.0 if eod_mask_loss else 1.0
    assert torch.equal(
        batch["loss_mask"], torch.tensor([[1, 1, boundary_loss, 1, 1], [1, 1, 1, boundary_loss, 1]])
    )
    expected_positions = (
        [row[:-1] for row in positions] if reset_position_ids else [list(range(5))] * 2
    )
    assert torch.equal(batch["position_ids"], torch.tensor(expected_positions))


def test_zephon_loader_constructs_its_own_tokenizer_from_identifier() -> None:
    pipeline = mock.MagicMock()
    pipeline.fetch_parallelism.return_value = pipeline
    pipeline.tokenize.return_value = pipeline
    pipeline.pack_flat.return_value = pipeline
    pipeline.shuffle.return_value = pipeline
    pipeline.batch.return_value = pipeline
    pipeline.options.return_value = pipeline
    pipeline.preflight_tokenizers.return_value = None
    pipeline.__iter__.return_value = iter(())
    dataset_type = mock.Mock()
    dataset_type.from_path.return_value = object()
    config = ZephonDataConfig(
        sources=(ZephonSource(name="source", path="data"),), canonical_replicas=1
    )

    with (
        mock.patch("megatron.training.datasets.zephon_dataloader.Pipeline", return_value=pipeline),
        mock.patch("megatron.training.datasets.zephon_dataloader.Dataset", dataset_type),
        mock.patch("megatron.training.datasets.zephon_dataloader.MixtureSpec"),
        mock.patch("megatron.training.datasets.zephon_dataloader.StaticMixtureWorkSource"),
        mock.patch("megatron.training.datasets.zephon_dataloader.TokenEstimation"),
    ):
        loader = MegatronZephonDataLoader(
            config,
            tokenizer_id="example/tokenizer",
            bos_token_id=11,
            eos_token_id=12,
            micro_batch_size=2,
            sequence_length=16,
            data_parallel_rank=0,
            data_parallel_size=1,
        )

    assert pipeline.tokenize.call_args.kwargs["tokenizer_id"] == "example/tokenizer"
    assert pipeline.tokenize.call_args.kwargs["bos_token_id"] == 11
    assert pipeline.tokenize.call_args.kwargs["eos_token_id"] == 12
    assert loader._eos_token_id == pipeline.tokenize.call_args.kwargs["eos_token_id"]
    assert "tokenizer" not in pipeline.tokenize.call_args.kwargs
    pipeline.preflight_tokenizers.assert_called_once_with()
    pipeline.__iter__.assert_not_called()


@pytest.mark.parametrize(
    ("special_tokens", "expected_bos", "expected_eos"),
    [("bos_eos", 11, 12), ("bos", 11, None), ("eos", None, 12), ("none", None, None)],
)
@pytest.mark.parametrize(
    ("source_names", "token_estimation", "expect_estimation"),
    [
        (("source",), None, False),
        (("prose", "code"), None, True),
        (("source",), True, True),
        (("prose", "code"), False, False),
    ],
)
def test_loader_applies_special_token_and_token_estimation_policies(
    special_tokens: str,
    expected_bos: int | None,
    expected_eos: int | None,
    source_names: tuple[str, ...],
    token_estimation: bool | None,
    expect_estimation: bool,
) -> None:
    pipeline = mock.MagicMock()
    for method in ("tokenize", "pack_flat", "shuffle", "batch", "options", "fetch_parallelism"):
        getattr(pipeline, method).return_value = pipeline
    config = ZephonDataConfig(
        sources=tuple(ZephonSource(name=name, path=name) for name in source_names),
        canonical_replicas=1,
        token_estimation=token_estimation,
        tokenize_special_tokens=special_tokens,
    )

    with (
        mock.patch("megatron.training.datasets.zephon_dataloader.Pipeline", return_value=pipeline),
        mock.patch("megatron.training.datasets.zephon_dataloader.Dataset"),
        mock.patch("megatron.training.datasets.zephon_dataloader.MixtureSpec"),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.StaticMixtureWorkSource"
        ) as work_source_type,
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.TokenEstimation"
        ) as token_estimation_type,
    ):
        loader = MegatronZephonDataLoader(
            config,
            tokenizer_id="example/tokenizer",
            bos_token_id=11,
            eos_token_id=12,
            micro_batch_size=2,
            sequence_length=16,
            data_parallel_rank=0,
            data_parallel_size=1,
        )

    tokenize_kwargs = pipeline.tokenize.call_args.kwargs
    assert tokenize_kwargs["special_tokens"] == special_tokens
    assert tokenize_kwargs["bos_token_id"] == expected_bos
    assert tokenize_kwargs["eos_token_id"] == expected_eos
    # EOD loss masking still uses the model-facing EOS whatever Zephon adds.
    assert loader._eos_token_id == 12
    pipeline.fetch_parallelism.assert_called_once_with(2)
    assert tokenize_kwargs["parallelism"] == 3
    assert pipeline.pack_flat.call_args.kwargs["parallelism"] == 1
    expected_estimation = token_estimation_type.return_value if expect_estimation else None
    assert work_source_type.call_args.kwargs["token_estimation"] is expected_estimation


def test_runtime_options_use_data_parallel_coordination_identity() -> None:
    config = SimpleNamespace(
        canonical_replicas=8,
        cache_dir="/cache",
        cache_limit_bytes="50gb",
        aggregate_dir="/aggregate",
        aggregate_store=None,
        run_id="run",
        runner="process",
        mtp_mode=None,
    )

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=16),
        mock.patch("torch.distributed.get_rank", return_value=11),
    ):
        options = _build_zephon_runtime_options(config, data_parallel_rank=2, data_parallel_size=4)

    io_options = options.pop("io_options")
    assert options == {
        "deterministic": True,
        "dp_degree": 4,
        "dp_group_id": 2,
        "world_size": 4,
        "global_rank": 2,
        "runner": "process",
        "mtp_mode": True,
        "canonical_replicas": 8,
        "aggregate_dir": "/aggregate",
        "run_id": "run",
    }
    assert isinstance(io_options, StoreOptions)
    assert io_options.cache.enabled is True
    assert str(io_options.cache.root) == "/cache"
    assert io_options.cache.limit_bytes == 50 * 1024**3


@pytest.mark.parametrize(
    ("aggregate_store", "data_parallel_size", "expected"),
    [(None, 2, "torch://"), ("torch://host:29500", 2, "torch://host:29500"), (None, 1, None)],
)
def test_runtime_options_aggregate_through_store_without_directory(
    aggregate_store: str | None, data_parallel_size: int, expected: str | None
) -> None:
    config = ZephonDataConfig(sources=(), aggregate_store=aggregate_store, run_id="run")

    options = _build_zephon_runtime_options(
        config, data_parallel_rank=0, data_parallel_size=data_parallel_size
    )

    assert "aggregate_dir" not in options
    assert options.get("aggregate_store") == expected


@pytest.mark.parametrize(
    ("canonical_replicas", "data_parallel_size", "num_batches_per_train_step", "message"),
    [
        (3, 2, 4, "divisible by the current data-parallel size"),
        (4, 2, 6, "complete lane-window boundaries"),
    ],
)
def test_loader_rejects_invalid_elastic_alignment(
    canonical_replicas: int, data_parallel_size: int, num_batches_per_train_step: int, message: str
) -> None:
    config = SimpleNamespace(
        sources=(), canonical_replicas=canonical_replicas, aggregate_dir="/aggregate", run_id="run"
    )

    with pytest.raises(ValueError, match=message):
        MegatronZephonDataLoader(
            config,
            tokenizer_id="example/tokenizer",
            bos_token_id=1,
            eos_token_id=2,
            micro_batch_size=1,
            sequence_length=16,
            data_parallel_rank=0,
            data_parallel_size=data_parallel_size,
            num_batches_per_train_step=num_batches_per_train_step,
        )


def _save_with_megatron(
    tmp_path: Path, *, dp_rank: int = 0, pp_size: int = 1, iteration: int = 7, state=None
) -> Path:
    """Write a dataloader checkpoint through Megatron's own save path; return where it landed."""

    if state is None:
        state = {"zephon": pickle.dumps("complete-global-state")}
    iterator = SimpleNamespace(iterable=SimpleNamespace(save_state=lambda: state))
    saved_paths = []
    real_save = torch.save
    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
        mock.patch(
            "megatron.training.checkpointing.get_pg_size", side_effect=lambda group: group.size
        ),
        mock.patch("megatron.training.checkpointing.torch.distributed.barrier"),
        mock.patch(
            "megatron.training.checkpointing.torch.save",
            side_effect=lambda obj, path: (saved_paths.append(path), real_save(obj, path)),
        ),
    ):
        maybe_save_dataloader_state(
            iterator,
            iteration,
            tmp_path,
            tp_group=SimpleNamespace(rank=0, size=1),
            pp_group=SimpleNamespace(rank=0, size=pp_size),
            dp_group=SimpleNamespace(rank=dp_rank, size=2),
            cp_group=SimpleNamespace(rank=0, size=1),
        )
    (path,) = saved_paths
    return Path(path)


@pytest.mark.parametrize("dp_rank", [0, 1])
def test_zephon_checkpoint_gathers_on_every_rank_but_only_dp0_writes(tmp_path, dp_rank):
    """All pipelines aggregate state without nonzero ranks touching checkpoint directories."""
    loader = MegatronZephonDataLoader.__new__(MegatronZephonDataLoader)
    loader._pipeline = mock.Mock()
    loader._pipeline.checkpoint.return_value = {"lanes": [0, 1]}
    iterator = SimpleNamespace(iterable=loader)

    with (
        mock.patch(
            "megatron.training.checkpointing.get_pg_rank", side_effect=lambda group: group.rank
        ),
        mock.patch(
            "megatron.training.checkpointing.get_pg_size", side_effect=lambda group: group.size
        ),
        mock.patch("megatron.training.checkpointing.torch.distributed.barrier") as barrier,
    ):
        maybe_save_dataloader_state(
            iterator,
            7,
            tmp_path,
            tp_group=SimpleNamespace(rank=0, size=1),
            pp_group=SimpleNamespace(rank=0, size=1),
            dp_group=SimpleNamespace(rank=dp_rank, size=2),
            cp_group=SimpleNamespace(rank=0, size=1),
        )

    loader._pipeline.checkpoint.assert_called_once_with()
    assert barrier.call_count == 2
    if dp_rank == 0:
        (path,) = tmp_path.rglob("*.pt")
        assert path.name == "train_dataloader_dprank000.pt"
        state = torch.load(path, weights_only=False)["dataloader_state_dict"]
        assert pickle.loads(state["zephon"]) == {"lanes": [0, 1]}
    else:
        assert not list(tmp_path.iterdir())


def _build_train_iterator(
    save_root,
    *,
    load_root=None,
    model_load="/model",
    pretrained=None,
    strict=False,
    dp_rank=0,
    dp_size=1,
    pp_size=1,
):
    """Run the provider and Megatron iterator restore, replacing the data source and groups."""
    loader = MegatronZephonDataLoader.__new__(MegatronZephonDataLoader)
    loader._pipeline = mock.Mock()
    args = _provider_args()
    args.load = model_load
    args.dataloader_save = save_root
    args.dataloader_load = load_root
    args.dataloader_type = "external"
    args.strict_dataloader_state_load = strict
    cfg = SimpleNamespace(
        data=SimpleNamespace(dataloader=args),
        checkpoint=SimpleNamespace(load=model_load, pretrained_checkpoint=pretrained),
    )
    with (
        mock.patch("megatron.training.training.get_run_config", return_value=cfg),
        mock.patch("megatron.training.training.build_train_valid_test_data_loaders") as build,
        mock.patch(
            "megatron.training.checkpointing.mpu.get_data_parallel_rank", return_value=dp_rank
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_pipeline_model_parallel_world_size",
            return_value=pp_size,
        ),
    ):
        loaders, _ = _call_provider(args, loader, dp_rank=dp_rank, dp_size=dp_size)
        build.return_value = loaders
        iterator, _, _ = build_train_valid_test_data_iterators(
            zephon_train_valid_test_datasets_provider
        )
    return iterator


@pytest.mark.parametrize("pp_size,ep_size", [(1, 1), (2, 1), (1, 8), (2, 8)])
def test_restore_path_matches_megatron_save_path(
    tmp_path: Path, pp_size: int, ep_size: int
) -> None:
    save_path = _save_with_megatron(tmp_path, pp_size=pp_size)

    with (
        mock.patch(
            "megatron.training.checkpointing.mpu.get_expert_model_parallel_world_size",
            return_value=ep_size,
        ),
        mock.patch(
            "megatron.training.checkpointing.mpu.get_expert_model_parallel_rank", return_value=5
        ),
        mock.patch("torch.load", wraps=torch.load) as read,
    ):
        iterator = _build_train_iterator(tmp_path, pp_size=pp_size)

    read.assert_called_once()
    assert Path(read.call_args.args[0]) == save_path
    assert save_path.name == "train_dataloader_dprank000.pt"
    iterator.iterable._pipeline.restore.assert_called_once_with("complete-global-state")


@pytest.mark.parametrize("saved_dp_size,resumed_dp_size", [(1, 2), (2, 1)])
def test_elastic_resume_uses_canonical_dp0_checkpoint_on_every_rank(
    tmp_path: Path, saved_dp_size: int, resumed_dp_size: int
) -> None:
    _save_with_megatron(tmp_path, dp_rank=0)
    if saved_dp_size > 1:
        _save_with_megatron(tmp_path, dp_rank=1, state={"zephon": b"noncanonical-state"})
    for rank in range(resumed_dp_size):
        iterator = _build_train_iterator(tmp_path, dp_rank=rank, dp_size=resumed_dp_size)
        iterator.iterable._pipeline.restore.assert_called_once_with("complete-global-state")


@pytest.mark.parametrize("destination", ["unset", "empty", "stale", "same"])
def test_explicit_dataloader_load_restores_once(tmp_path: Path, destination: str) -> None:
    source = tmp_path / "source"
    save_root = {"unset": None, "same": source}.get(destination, tmp_path / "destination")
    path = _save_with_megatron(source)
    if destination == "stale":
        _save_with_megatron(save_root, state={"zephon": pickle.dumps("wrong-stream")})

    with mock.patch("torch.load", wraps=torch.load) as read:
        iterator = _build_train_iterator(save_root, load_root=source)

    read.assert_called_once()
    assert Path(read.call_args.args[0]) == path
    iterator.iterable._pipeline.restore.assert_called_once_with("complete-global-state")


@pytest.mark.parametrize("strict", [False, True])
def test_empty_load_path_does_not_read_save_directory(tmp_path: Path, strict: bool) -> None:
    _save_with_megatron(tmp_path)
    with mock.patch("torch.load", wraps=torch.load) as read:
        with pytest.raises(ValueError, match="--dataloader-load cannot be empty"):
            _build_train_iterator(tmp_path, load_root="", strict=strict)
    read.assert_not_called()


def test_requested_resume_requires_matching_dataloader_checkpoint(tmp_path: Path) -> None:
    _save_with_megatron(tmp_path)
    source = tmp_path / "source"
    _save_with_megatron(source, iteration=6)
    with pytest.raises(FileNotFoundError, match="source.*iter_0000007"):
        _build_train_iterator(tmp_path, load_root=source)
    with pytest.raises(FileNotFoundError, match="iter_0000007"):
        _build_train_iterator(source)
    with pytest.raises(ValueError, match="--dataloader-load or --dataloader-save"):
        _build_train_iterator(None)


def test_strict_resume_at_iteration_zero_requires_state(tmp_path: Path, resume_train_state) -> None:
    resume_train_state.iteration = 0
    source = tmp_path / "source"
    _save_with_megatron(tmp_path, iteration=0)
    with pytest.raises(FileNotFoundError, match="source.*iter_0000000"):
        _build_train_iterator(tmp_path, load_root=source, strict=True)

    path = _save_with_megatron(source, iteration=0)
    with mock.patch("torch.load", wraps=torch.load) as read:
        iterator = _build_train_iterator(tmp_path, load_root=source, strict=True)
    read.assert_called_once()
    assert Path(read.call_args.args[0]) == path
    iterator.iterable._pipeline.restore.assert_called_once_with("complete-global-state")


@pytest.mark.parametrize(
    "initial_load,strict",
    [("ordinary", False)]
    + [(mode, strict) for mode in ("fresh", "finetune", "pretrained") for strict in (False, True)],
)
def test_iteration_zero_starts_a_fresh_dataloader_stream(
    tmp_path: Path, resume_train_state, initial_load: str, strict: bool
) -> None:
    resume_train_state.iteration = 0
    resume_train_state.effective_finetune = initial_load == "finetune"
    _save_with_megatron(tmp_path, iteration=0)
    with mock.patch("torch.load", wraps=torch.load) as read:
        iterator = _build_train_iterator(
            tmp_path,
            model_load=None if initial_load == "fresh" else "/model",
            pretrained="/initial" if initial_load == "pretrained" else None,
            strict=strict,
        )

    read.assert_not_called()
    iterator.iterable._pipeline.restore.assert_not_called()


@pytest.mark.parametrize(
    "payload",
    [
        ["not", "a", "mapping"],
        {"unexpected": 7},
        {"dataloader_state_dict": []},
        {"dataloader_state_dict": {"zephon": b"invalid"}},
    ],
)
def test_malformed_dataloader_checkpoint_raises_useful_error(tmp_path: Path, payload) -> None:
    path = _save_with_megatron(tmp_path)
    torch.save(payload, path)

    with pytest.raises(RuntimeError, match="Failed to restore dataloader state") as error:
        _build_train_iterator(tmp_path)
    assert str(path) in str(error.value)
    assert error.value.__cause__ is not None


def test_unreadable_dataloader_checkpoint_raises_useful_error(tmp_path: Path) -> None:
    _save_with_megatron(tmp_path)
    source = tmp_path / "source"
    path = _save_with_megatron(source)
    path.write_bytes(b"not a torch checkpoint")

    with pytest.raises(RuntimeError, match="Failed to restore dataloader state") as error:
        _build_train_iterator(tmp_path, load_root=source)
    assert str(path) in str(error.value)
    assert error.value.__cause__ is not None


def test_restore_state_rejects_malformed_opaque_checkpoint() -> None:
    loader = MegatronZephonDataLoader.__new__(MegatronZephonDataLoader)

    with pytest.raises(ValueError, match="contain bytes"):
        loader.restore_state({"zephon": "not-bytes"})
    with pytest.raises(ValueError, match="Unable to deserialize"):
        loader.restore_state({"zephon": b"not-a-pickle"})

    loader._pipeline = mock.Mock()
    loader._pipeline.restore.side_effect = RuntimeError("incompatible")
    with pytest.raises(ValueError, match="malformed or incompatible"):
        loader.restore_state({"zephon": pickle.dumps({"state": 1})})


def test_restore_state_leaves_iterator_initialization_lazy() -> None:
    loader = MegatronZephonDataLoader.__new__(MegatronZephonDataLoader)
    loader._pipeline = mock.MagicMock()
    loader._iterator = object()

    loader.restore_state({"zephon": pickle.dumps({"state": 1})})

    loader._pipeline.restore.assert_called_once_with({"state": 1})
    loader._pipeline.__iter__.assert_not_called()
    assert loader._iterator is None


def _provider_args():
    return SimpleNamespace(
        eval_iters=0,
        context_parallel_size=1,
        rampup_batch_size=None,
        zephon_data_config=str(
            Path(__file__).resolve().parents[3] / "examples/zephon/local_jsonl.toml"
        ),
        zephon_canonical_replicas=None,
        zephon_aggregate_dir=None,
        zephon_aggregate_store=None,
        zephon_run_id=None,
        micro_batch_size=2,
        seq_length=16,
        tokenizer_type="HuggingFaceTokenizer",
        tokenizer_model="example/tokenizer",
        save=None,
        dataloader_save=None,
        virtual_pipeline_model_parallel_size=None,
        inprocess_restart=False,
        reset_attention_mask=False,
        dataloader_inter_document_masking=True,
        reset_position_ids=True,
        eod_mask_loss=True,
    )


def _call_provider(args, loader, *, dp_rank, dp_size):
    tokenizer = SimpleNamespace(bos_id=11, eos_id=12)

    with (
        mock.patch("megatron.training.datasets.zephon_dataloader.get_args", return_value=args),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.is_pipeline_first_stage",
            return_value=False,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.is_pipeline_last_stage",
            return_value=False,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.get_data_parallel_rank",
            return_value=dp_rank,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.get_data_parallel_world_size",
            return_value=dp_size,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.get_num_microbatches", return_value=2
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.MegatronZephonDataLoader",
            return_value=loader,
        ) as loader_type,
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.get_tokenizer", return_value=tokenizer
        ),
    ):
        return zephon_train_valid_test_datasets_provider([]), loader_type


def test_provider_gives_zephon_its_own_tokenizer_identifier() -> None:
    loader = object()
    result, loader_type = _call_provider(_provider_args(), loader, dp_rank=1, dp_size=2)

    assert loader_type.call_args.kwargs["tokenizer_id"] == "example/tokenizer"
    assert loader_type.call_args.kwargs["bos_token_id"] == 11
    assert loader_type.call_args.kwargs["eos_token_id"] == 12
    assert loader_type.call_args.kwargs["reset_position_ids"] is True
    assert loader_type.call_args.kwargs["eod_mask_loss"] is True
    assert loader_type.call_args.kwargs["return_cu_seqlens"] is True
    assert loader_type.call_args.kwargs["num_batches_per_train_step"] == 4
    assert result == (loader, None, None)


def _valid_launch_args(**overrides):
    values = {
        "eval_iters": 0,
        "context_parallel_size": 1,
        "rampup_batch_size": None,
        "step_batch_size_schedule": None,
        "save": None,
        "dataloader_save": None,
        "virtual_pipeline_model_parallel_size": None,
        "inprocess_restart": False,
        "reset_attention_mask": False,
        "dataloader_inter_document_masking": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"step_batch_size_schedule": "0:8 1000:16"}, "--step-batch-size-schedule"),
        ({"save": "/model"}, "--save requires --dataloader-save"),
        ({"virtual_pipeline_model_parallel_size": 2}, "virtual pipeline parallelism"),
        ({"inprocess_restart": True}, "--inprocess-restart"),
        ({"reset_attention_mask": True}, "--dataloader-inter-document-masking"),
    ],
)
def test_unsupported_launch_configurations_are_rejected(overrides, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _validate_zephon_launch(_valid_launch_args(**overrides))


def test_explicit_inter_document_masking_allows_legacy_reset_attention_flag() -> None:
    _validate_zephon_launch(
        _valid_launch_args(reset_attention_mask=True, dataloader_inter_document_masking=True)
    )


def test_provider_skips_unused_middle_pipeline_stages() -> None:
    args = _valid_launch_args()

    with (
        mock.patch("megatron.training.datasets.zephon_dataloader.get_args", return_value=args),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.get_tensor_model_parallel_rank",
            return_value=0,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.is_pipeline_first_stage",
            return_value=False,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.mpu.is_pipeline_last_stage",
            return_value=False,
        ),
        mock.patch(
            "megatron.training.datasets.zephon_dataloader.load_zephon_data_config"
        ) as load_config,
    ):
        result = zephon_train_valid_test_datasets_provider([])

    assert result == (None, None, None)
    load_config.assert_not_called()


def test_provider_rejects_batch_size_rampup() -> None:
    args = _valid_launch_args(rampup_batch_size=[4, 4, 100])

    with (
        mock.patch("megatron.training.datasets.zephon_dataloader.get_args", return_value=args),
        pytest.raises(ValueError, match="does not support batch-size ramp-up"),
    ):
        zephon_train_valid_test_datasets_provider([])


def test_unsupported_tokenizer_type_is_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="requires --tokenizer-type HuggingFaceTokenizer"):
        _zephon_tokenizer_id_from_args(
            SimpleNamespace(tokenizer_type="TikTokenizer", tokenizer_model="example/tokenizer")
        )


def test_missing_zephon_tokenizer_identifier_is_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="non-empty --tokenizer-model"):
        _zephon_tokenizer_id_from_args(
            SimpleNamespace(tokenizer_type="HuggingFaceTokenizer", tokenizer_model=None)
        )
