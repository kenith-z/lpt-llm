"""LPT v2 工作流数据与 tokenizer 装配。"""

from __future__ import annotations

import hashlib
from pathlib import Path

from transformers import AutoTokenizer

from lpt_config import DEFAULT_TRAINING_SEED, TOKENIZER_PATH, GlobalConfig
from lpt_data import (
    build_streaming_manifest_dataset,
    load_dataset_manifest,
    load_dataset_records,
    prepare_tokenizer,
    summarize_dataset_sources,
    summarize_dataset_types,
)

def build_local_tokenizer(tokenizer_path=TOKENIZER_PATH):
    """加载本地 DS tokenizer。"""
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        trust_remote_code=True,
        local_files_only=True,
    )
    return prepare_tokenizer(tokenizer)


def _hash_file_sha256(path):
    """计算文件 SHA256；文件不存在时返回 None。"""
    if path is None or not Path(path).exists():
        return None
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_tokenizer_metadata(tokenizer, tokenizer_path=TOKENIZER_PATH):
    """生成 tokenizer 元数据。"""
    resolved_path = None if tokenizer_path is None else Path(tokenizer_path)
    tokenizer_config_path = None if resolved_path is None else resolved_path / "tokenizer_config.json"
    special_tokens_map = {
        key: str(value)
        for key, value in (getattr(tokenizer, "special_tokens_map", {}) or {}).items()
    }
    # tokenizer 元数据会写入 trainer_state/checkpoint，后续评测用它判断产物是否可追溯。
    return {
        "tokenizer_path": None if resolved_path is None else str(resolved_path),
        "tokenizer_name_or_path": str(getattr(tokenizer, "name_or_path", "")),
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "tokenizer_config_sha256": _hash_file_sha256(tokenizer_config_path),
        "vocab_size": len(tokenizer),
        "bos_token": getattr(tokenizer, "bos_token", None),
        "bos_token_id": getattr(tokenizer, "bos_token_id", None),
        "eos_token": getattr(tokenizer, "eos_token", None),
        "eos_token_id": getattr(tokenizer, "eos_token_id", None),
        "pad_token": getattr(tokenizer, "pad_token", None),
        "pad_token_id": getattr(tokenizer, "pad_token_id", None),
        "special_tokens_map": special_tokens_map,
    }


def load_dataset_from_manifest(
    manifest_path,
    *,
    expected_types,
    seed=DEFAULT_TRAINING_SEED,
    shuffle_buffer_size=None,
    reader_num_workers=0,
    reader_chunk_bytes=32 * 1024 * 1024,
):
    """按 manifest 构造流式训练数据集。"""
    dataset = build_streaming_manifest_dataset(
        manifest_path,
        expected_types=expected_types,
        shuffle_buffer_size=shuffle_buffer_size or GlobalConfig.dataset_shuffle_buffer_size,
        seed=seed,
        reader_num_workers=reader_num_workers,
        reader_chunk_bytes=reader_chunk_bytes,
    )
    print(f"manifest={manifest_path}")
    print(f"datasets={dataset.loaded_datasets}")
    print(f"types={dataset.summary_types}")
    print(f"sources={dataset.summary_sources}")
    return dataset


def consumed_cache_paths(progress):
    """按原始源文件标识保护已经参与训练的缓存，包括未完成的 epoch。"""
    return tuple(
        entry["entry_key"] for entry in (progress or {}).get("entries", ())
        if entry.get("total_consumed_samples", 0) > 0
    )


def _completed_chat_cache_entries(manifest_path, cache_dir, tokenizer, args, resume_checkpoint, *, progress=None):
    """只跳过进度已完成且缓存仍与当前编码策略一致的源文件。"""
    if resume_checkpoint is None:
        return {}
    from lpt_data.chat_token_cache_dataset import (
        ChatTokenCache,
        chat_cache_matches,
        ChatTokenCacheManifestDataset,
        _encoding_signature,
        chat_cache_subdir_name,
    )
    from lpt_data.io import entry_progress_key, load_manifest_entries, resolve_manifest_dataset_path
    from lpt_training import load_data_progress

    if progress is None:
        progress = load_data_progress(resume_checkpoint)
    if not isinstance(progress, dict):
        return {}
    progress_entries = progress.get("entries")
    if not isinstance(progress_entries, list):
        return {}
    previous = {
        item["entry_key"]: item
        for item in progress_entries
        if isinstance(item, dict) and isinstance(item.get("entry_key"), str)
    }
    from lpt_data.cache import tokenizer_fingerprint

    tokenizer_identity = tokenizer_fingerprint(tokenizer, None)
    encoding = _encoding_signature(
        thinking_mode=args.thinking_mode,
        max_sequence_length=None,
        expected_types={"chat"},
    )
    manifest_path, entries = load_manifest_entries(manifest_path)
    completed = {}
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("enabled", True) is False:
            continue
        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        path = resolve_manifest_dataset_path(manifest_path, raw_path)
        key = entry_progress_key(entry.get("name") or path.stem, path)
        state = previous.get(key)
        if not state:
            continue
        # 完成记录仅适用于原采样策略；策略变化交给训练器校验并给出续训错误。
        if (
            float(state.get("weight", 1.0)) != float(entry.get("weight", 1.0))
            or state.get("sample_limit") != entry.get("sample_limit")
        ):
            continue
        target_samples = int(state.get("target_total_samples", 0) or 0)
        source_count = int(state.get("source_record_count", -1))
        if (
            int(state.get("completed_epochs", 0) or 0) < int(args.epochs)
            or int(state.get("total_consumed_samples", 0) or 0) < target_samples
            or source_count < 0
        ):
            continue
        cache_path = Path(cache_dir) / chat_cache_subdir_name(path)
        if not cache_path.is_dir():
            continue
        try:
            cache = ChatTokenCache(cache_path)
            try:
                compatible = (
                    chat_cache_matches(cache, [path], tokenizer_identity=tokenizer_identity, encoding=encoding)
                    and state["source_content_hash"] == ChatTokenCacheManifestDataset._cache_fingerprint(cache)
                    and len(cache) == source_count
                )
            finally:
                cache.close()
        except (OSError, ValueError, KeyError, TypeError):
            compatible = False
        if compatible:
            completed[key] = source_count
    return completed


def load_chat_training_dataset(manifest_path, tokenizer, args, *, resume_checkpoint=None):
    """统一构造 SFT/LoRA 对话数据集，优先复用按源文件生成的预编码缓存。

    缓存只保存单条样本的训练序列；epoch 洗牌、窗口截断和 batch packing
    仍由训练阶段决定。磁盘或编码器不可用时保留 JSONL 流式回退路径。
    """
    from lpt_data.chat_token_cache_dataset import (
        ChatTokenCacheManifestDataset,
        ensure_manifest_chat_token_cache,
    )

    from lpt_data.token_cache_dataset import ResumeCacheConflict
    from lpt_training import load_data_progress

    cache_dir = getattr(args, "token_cache_dir", None)
    if getattr(args, "token_cache_enabled", False) and cache_dir is not None:
        try:
            progress = load_data_progress(resume_checkpoint) if resume_checkpoint is not None else {}
            completed_entries = _completed_chat_cache_entries(
                manifest_path, cache_dir, tokenizer, args, resume_checkpoint, progress=progress,
            )
            from lpt_data.io import load_manifest_entries, resolve_manifest_dataset_path, entry_progress_key

            _, manifest_entries = load_manifest_entries(manifest_path)
            skip_paths = [
                resolve_manifest_dataset_path(manifest_path, entry["path"])
                for entry in manifest_entries
                if isinstance(entry, dict)
                and entry.get("enabled", True) is not False
                and isinstance(entry.get("path"), str)
                and entry_progress_key(
                    entry.get("name") or Path(entry["path"]).stem,
                    resolve_manifest_dataset_path(manifest_path, entry["path"]),
                ) in completed_entries
            ]
            cache_dir = ensure_manifest_chat_token_cache(
                manifest_path,
                cache_dir,
                tokenizer,
                expected_types={"chat"},
                thinking_mode=args.thinking_mode,
                # 保留完整样本，LongRoPE2 可在每个 batch 动态选取窗口。
                max_sequence_length=None,
                num_workers=args.data_reader_num_workers,
                chunk_bytes=args.data_reader_chunk_bytes,
                skip_paths=skip_paths,
                consumed_paths=consumed_cache_paths(progress),
            )
            dataset = ChatTokenCacheManifestDataset(
                manifest_path=manifest_path,
                cache_dir=cache_dir,
                expected_types={"chat"},
                shuffle_buffer_size=GlobalConfig.dataset_shuffle_buffer_size,
                seed=args.seed,
                completed_entries=completed_entries,
                max_sequence_length=None,
            )
            print(f"manifest={manifest_path}")
            print(f"token_cache={cache_dir}")
            print(f"datasets={dataset.loaded_datasets}")
            print(f"types={dataset.summary_types}")
            print(f"sources={dataset.summary_sources}")
            return dataset, cache_dir
        except ResumeCacheConflict:
            raise
        except Exception as exc:
            if getattr(args, "build_cache_only", False):
                raise RuntimeError("对话 token cache 构建失败。") from exc
            print(f"对话 token cache 不可用，回退 JSONL 流式读取: {exc}")

    if getattr(args, "build_cache_only", False):
        raise ValueError("只构建缓存时必须启用 token cache 并设置缓存目录。")
    dataset = load_dataset_from_manifest(
        manifest_path,
        expected_types={"chat"},
        seed=args.seed,
        reader_num_workers=args.data_reader_num_workers,
        reader_chunk_bytes=args.data_reader_chunk_bytes,
    )
    return dataset, None


def load_structured_dataset(dataset_path, *, expected_types=None):
    """直接读取单个 structured JSONL 数据集。"""
    records = load_dataset_records(dataset_path)
    if expected_types is not None:
        invalid_types = sorted({record["type"] for record in records} - set(expected_types))
        if invalid_types:
            raise ValueError(f"{dataset_path} 包含不被允许的样本类型: {invalid_types}")
    print(f"dataset={dataset_path}")
    print(f"types={summarize_dataset_types(records)}")
    print(f"sources={summarize_dataset_sources(records)}")
    return records


def load_eval_dataset(eval_manifest_path, *, expected_types):
    """按需加载验证 manifest。"""
    if eval_manifest_path is None:
        return None
    records, loaded_datasets = load_dataset_manifest(eval_manifest_path, expected_types=expected_types)
    print(f"eval_manifest={eval_manifest_path}")
    print(f"eval_datasets={loaded_datasets}")
    return records
