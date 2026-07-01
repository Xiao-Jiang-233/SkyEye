# ============ data/dataset.py ============
"""数据集加载：ImageFolder -> DataLoader，含类别权重计算"""
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
import zipfile
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from config import CONFIG
from data.augmentations import get_train_transforms, get_val_transforms

_CACHE_SCHEMA_VERSION = 2
_MANIFEST_NAME = ".manifest.json"
_PREPARED_CACHE = {}
# 项目根目录（config.py 所在目录），用于解析相对路径
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _seed_worker(worker_id):
    """从 DataLoader generator 派生 Python/NumPy worker 随机种子。"""
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def _make_generator(seed):
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _normalize_entry(entry):
    """
    将 data_roots 条目统一为 {"path": str, "class_map": dict}

    Args:
        entry: str | dict — 字符串路径或含 path + class_map 的字典

    Returns:
        dict: {"path": str, "class_map": dict}
    """
    if isinstance(entry, str):
        return {"path": entry, "class_map": {}}
    if isinstance(entry, dict):
        return {"path": entry["path"], "class_map": entry.get("class_map", {})}
    raise TypeError(f"data_roots 条目类型错误: {type(entry)}，应为 str 或 dict")


def _collect_class_names(src_dir):
    """
    从数据源目录收集所有唯一的类目录名

    自动识别平铺型和嵌套型（train/test/{class}/）结构。

    Args:
        src_dir: str — 数据源根目录

    Returns:
        list[str]: 去重后的类目录名列表
    """
    top_dirs = [d for d in os.listdir(src_dir)
                if os.path.isdir(os.path.join(src_dir, d)) and not d.startswith('_')]
    top_set = set(top_dirs)
    SPLIT_KEYS = {'train', 'test', 'val', 'validation'}

    if top_set & SPLIT_KEYS:
        # 嵌套型：从 split 子目录收集类名
        classes = set()
        for split_name in sorted(top_set & SPLIT_KEYS):
            split_dir = os.path.join(src_dir, split_name)
            for cls in os.listdir(split_dir):
                if os.path.isdir(os.path.join(split_dir, cls)):
                    classes.add(cls)
        return sorted(classes)
    else:
        # 平铺型：顶层目录即为类名
        return top_dirs


def _collect_zip_class_names(zip_path):
    """不解压 ZIP，直接从成员路径识别类别目录。"""
    member_parts = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue
            parts = [
                part
                for part in member.filename.replace("\\", "/").split("/")
                if part
            ]
            if any(part.startswith((".", "_")) for part in parts):
                continue
            if len(parts) >= 2:
                member_parts.append(parts)

    if not member_parts:
        return []

    top_dirs = {parts[0] for parts in member_parts}
    if len(top_dirs) == 1:
        # 如果大部分成员深度 >= 3，剥离外壳目录
        # 浅层文件（如 test.csv）不应阻止剥离
        deep = [p for p in member_parts if len(p) >= 3]
        shallow = [p for p in member_parts if len(p) == 2]
        if deep and len(deep) >= len(shallow):
            member_parts = [p[1:] for p in deep]
            top_dirs = {parts[0] for parts in member_parts}

    split_keys = {"train", "test", "val", "validation"}
    if top_dirs & split_keys:
        return sorted({
            parts[1]
            for parts in member_parts
            if len(parts) >= 3 and parts[0] in split_keys
        })
    return sorted(top_dirs)


def _collect_entry_class_names(entry):
    source_path = entry["path"]
    if os.path.isfile(source_path) and source_path.lower().endswith(".zip"):
        return _collect_zip_class_names(source_path)

    src_dir = _resolve_src_dir(entry)
    if src_dir is None:
        return []
    return _collect_class_names(src_dir)


def _auto_class_map(src_class_dirs, target_classes, aliases):
    """
    自动生成类名映射：源目录名 -> 标准类名

    匹配规则（按优先级）:
    1. 精确匹配 class_names -> 无需映射
    2. 命中 aliases 表，且目标在 class_names 中 -> 用别名映射
    3. 命中 aliases 表，但目标不在 class_names 中 -> 不映射，下游跳过
    4. 模糊匹配（小写后完全一致）-> 自动关联
    5. 以上都不匹配 -> 不映射，保留原名，下游因不在 class_names 自动跳过

    Args:
        src_class_dirs: list[str] — 源数据集下的类目录名
        target_classes: list[str] — 目标类别名（class_names）
        aliases: dict — 别名映射表

    Returns:
        dict: {src_name: target_name}  需要重命名的映射（不含跳过类）
    """
    class_map = {}
    target_set = set(target_classes)
    target_lower = {t.lower(): t for t in target_classes}

    for src in src_class_dirs:
        # 1) 精确匹配
        if src in target_set:
            continue

        # 2) 查别名表
        if src in aliases:
            mapped = aliases[src]
            if mapped in target_set:
                class_map[src] = mapped
                continue
            # 别名目标不在 class_names -> 不映射，保留原名，下游跳过

        # 3) 模糊匹配（小写后完全一致）
        src_lower = src.lower()
        if src_lower in target_lower:
            class_map[src] = target_lower[src_lower]
            continue

        # 4) 无法匹配 -> 不映射，保留原名，下游 _iter_class_dirs 跳过

    return class_map


def _scan_datasets_dir(datasets_root, target_classes, aliases):
    """
    自动扫描 datasets/ 目录，发现所有可用的数据源

    搜索策略:
    a) <hash>/weather_classification/  — 标准 weather 数据集目录
    b) <hash>/*.zip                    — zip 压缩包（含 weather 类别子目录）
    c) <hash>/ 直接包含类目录           — 无外层壳的情况

    Args:
        datasets_root: str — datasets/ 目录路径
        target_classes: list[str] — 目标类别
        aliases: dict — 类名别名表

    Returns:
        list[dict]: [{"path": ..., "class_map": {...}}, ...]
    """
    if not os.path.isdir(datasets_root):
        print(f"  [!] datasets/ directory not found: {datasets_root}")
        return []

    entries = []
    for import_name in sorted(os.listdir(datasets_root)):
        import_dir = os.path.join(datasets_root, import_name)
        if not os.path.isdir(import_dir) or import_name.startswith('.'):
            continue

        found = False

        # a) 查找 weather_classification/ 子目录
        weather_dir = os.path.join(import_dir, "weather_classification")
        if os.path.isdir(weather_dir):
            entries.append({"path": weather_dir, "class_map": {}})
            found = True

        # b) 查找 .zip 文件
        for fname in sorted(os.listdir(import_dir)):
            if fname.lower().endswith('.zip'):
                zip_path = os.path.join(import_dir, fname)
                entries.append({"path": zip_path, "class_map": {}})
                found = True

        # c) 直接包含类目录（无 weather_classification 壳）
        if not found:
            subdirs = [d for d in os.listdir(import_dir)
                       if os.path.isdir(os.path.join(import_dir, d)) and not d.startswith('_')]
            # 检查是否有子目录名匹配我们的类别（精确或别名）
            matched = sum(1 for d in subdirs
                          if d in target_classes or d in aliases or d.lower() in [t.lower() for t in target_classes])
            if matched >= 2:  # 至少匹配2个类别才认为是合法数据源
                entries.append({"path": import_dir, "class_map": {}})
                found = True

        if not found:
            print(f"  [!] Skipping {import_name}: no weather_classification/, zip, or class dirs found")

    return entries


def _get_data_roots(verbose=True):
    """
    获取所有数据源（归一化后），支持 auto / 列表 / 向后兼容

    - "auto": 自动扫描 datasets/ 发现所有导入
    - list:  手动指定的数据源列表
    - 回退:  读取旧版 data_root 单路径

    Args:
        verbose: 是否打印自动发现详情（prepare_data 缓存命中时不打印）

    Returns:
        list[dict]: [{"path": ..., "class_map": {...}}, ...]
    """
    cfg = CONFIG
    raw = cfg.get("train_data_root", cfg.get("data_roots", []))

    # --- auto 模式：自动发现 ---
    if raw == "auto":
        target = cfg.get("class_names", [])
        aliases = cfg.get("class_aliases", {})
        datasets_root = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "datasets",
        )
        if verbose:
            print("=" * 50)
            print("Auto-discovering datasets in datasets/ ...")
            print(f"  Target classes: {target}")
            print(f"  Aliases: {aliases}")
            print("=" * 50)

        entries = _scan_datasets_dir(datasets_root, target, aliases)

        if not entries:
            raise ValueError(
                "auto 模式未发现任何数据集！请确认 datasets/ 目录下有导入的数据。\n"
                "或手动指定 data_roots 列表。"
            )

        # 对每个自动发现的条目，自动生成 class_map
        try:
            for entry in entries:
                # 收集所有源类名（支持嵌套型 train/test/{class}/）
                src_classes = _collect_entry_class_names(entry)
                auto_map = _auto_class_map(src_classes, target, aliases)
                if auto_map:
                    entry["class_map"] = auto_map
        except Exception:
            _cleanup_resolved_sources(entries)
            raise

        if verbose:
            print(f"Auto-discovered {len(entries)} data source(s)\n")
        return entries

    # --- 列表模式：手动指定 ---
    if isinstance(raw, list) and raw:
        return [_normalize_entry(e) for e in raw]

    raise ValueError("config 中缺少 data_roots，请至少配置一个数据源路径")


def _print_auto_discover_summary(entries):
    """仅在真正重建缓存时打印数据源发现摘要（非缓存命中路径）。"""
    sources = []
    for entry in entries:
        path = entry.get("path", "?")
        class_map = entry.get("class_map", {})
        name = os.path.basename(path)
        if class_map:
            alias_summary = ", ".join(
                f"{s}->{t}" for s, t in sorted(class_map.items())
            )
            sources.append(f"{name} (class_map: {alias_summary})")
        else:
            sources.append(name)
    print(f"[数据缓存] 重建数据缓存，数据源: {', '.join(sources)}")


def _resolve_src_dir(entry):
    """
    解析数据源的实际目录路径

    - 目录直接返回
    - .zip 文件自动解压到临时目录，返回解压后的路径

    Args:
        entry: dict — {"path": ..., "class_map": ...}

    Returns:
        str | None: 可遍历的目录路径，不存在则返回 None
    """
    resolved_path = entry.get("_resolved_path")
    if resolved_path and os.path.isdir(resolved_path):
        return resolved_path

    src_path = entry["path"]

    # 解析相对路径：相对于项目根目录
    if not os.path.isabs(src_path):
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        src_path = os.path.join(project_root, src_path)
        entry["_resolved_abs"] = src_path

    if not os.path.exists(src_path):
        print(f"  [!] Source not found: {src_path}")
        return None

    # 如果是 zip 文件，解压到临时目录
    if os.path.isfile(src_path) and src_path.lower().endswith('.zip'):
        tmp_dir = tempfile.mkdtemp(prefix="skyeye_data_")
        print(f"  [ZIP] Extracting: {src_path} -> {tmp_dir}")
        try:
            with zipfile.ZipFile(src_path, 'r') as zf:
                temp_root = os.path.abspath(tmp_dir)
                for member in zf.infolist():
                    destination = os.path.abspath(
                        os.path.join(tmp_dir, member.filename)
                    )
                    if os.path.commonpath([temp_root, destination]) != temp_root:
                        raise ValueError(
                            f"ZIP 包含越界路径，拒绝解压: {member.filename}"
                        )
                zf.extractall(tmp_dir)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise
        # 如果 zip 内只有一层子目录，自动进入（去掉外层壳）
        members = [f for f in os.listdir(tmp_dir)
                   if os.path.isdir(os.path.join(tmp_dir, f)) and not f.startswith('_')]
        if len(members) == 1 and not any(
                os.path.isfile(os.path.join(tmp_dir, f)) for f in os.listdir(tmp_dir)
        ):
            resolved_path = os.path.join(tmp_dir, members[0])
        else:
            resolved_path = tmp_dir
        entry["_temp_root"] = tmp_dir
        entry["_resolved_path"] = resolved_path
        return resolved_path

    # 普通目录
    if os.path.isdir(src_path):
        return src_path

    print(f"  [!] Source is not a directory or zip: {src_path}")
    return None


def _cleanup_resolved_sources(entries):
    """清理本轮自动解压生成的 ZIP 临时目录。"""
    for entry in entries:
        temp_root = entry.pop("_temp_root", None)
        entry.pop("_resolved_path", None)
        if temp_root:
            shutil.rmtree(temp_root, ignore_errors=True)


def _iter_class_dirs(src_dir, class_map, target_classes, skip_classes=None):
    """
    遍历数据源目录，生成 (src_label, file_paths, dst_class_name)

    自动识别两种目录结构：
    - 平铺型：src/cloudy/*.jpg, src/haze/*.jpg ...
    - 嵌套型：src/train/cloudy/*.jpg, src/test/cloudy/*.jpg ...  -> 自动合并 train+test

    Args:
        src_dir: str — 数据源根目录
        class_map: dict — {src_name: dst_name} 类名映射
        target_classes: list[str] — 目标类别列表
        skip_classes: set | None — 暂时跳过的类别（即使映射到 target_classes 也跳过）

    Yields:
        (label: str, files: list[str], dst_class_name: str)
    """
    skip = set(skip_classes or [])
    top_dirs = [d for d in os.listdir(src_dir)
                if os.path.isdir(os.path.join(src_dir, d)) and not d.startswith('_')]
    top_dir_set = set(top_dirs)

    # 判断是否为嵌套型（含 train/test/val 子目录）
    SPLIT_KEYS = {'train', 'test', 'val', 'validation'}
    if top_dir_set & SPLIT_KEYS:
        # 嵌套型：从各 split 中收集类别文件，合并同名类
        class_files = {}  # {dst_class_name: [(label, file_path)]}
        for split_name in sorted(top_dir_set & SPLIT_KEYS):
            split_dir = os.path.join(src_dir, split_name)
            for src_cls in sorted(os.listdir(split_dir)):
                cls_dir = os.path.join(split_dir, src_cls)
                if not os.path.isdir(cls_dir):
                    continue
                dst_cls = class_map.get(src_cls, src_cls)
                if target_classes and dst_cls not in target_classes:
                    continue
                if dst_cls in skip:
                    continue
                files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                         if os.path.isfile(os.path.join(cls_dir, f))]
                label = f"{split_name}/{src_cls}"
                class_files.setdefault(dst_cls, []).append((label, files))
        # 输出合并后的每类
        for dst_cls, batches in sorted(class_files.items()):
            all_files = []
            labels = []
            for lbl, flist in batches:
                all_files.extend(flist)
                labels.append(f"{lbl}({len(flist)})")
            yield (", ".join(labels), all_files, dst_cls)
    else:
        # 平铺型：顶层目录即为类目录
        for src_cls in sorted(top_dirs):
            cls_dir = os.path.join(src_dir, src_cls)
            files = [os.path.join(cls_dir, f) for f in os.listdir(cls_dir)
                     if os.path.isfile(os.path.join(cls_dir, f))]
            dst_cls = class_map.get(src_cls, src_cls)
            if target_classes and dst_cls not in target_classes:
                print(f"    [!] {src_cls}->{dst_cls}: not in class_names, skipping")
                continue
            if dst_cls in skip:
                print(f"    [skip] {src_cls}->{dst_cls}: in skip_classes, skipping")
                continue
            yield (src_cls, files, dst_cls)


def _canonical_json(data):
    return json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _source_signature(entry):
    """生成数据源指纹，检测源目录或 ZIP 是否发生变化。"""
    source_path = os.path.abspath(entry["path"])
    signature = {
        "path": source_path,
        "class_map": entry.get("class_map", {}),
    }

    if not os.path.exists(source_path):
        signature["kind"] = "missing"
        return signature

    stat = os.stat(source_path)
    signature["mtime_ns"] = stat.st_mtime_ns
    if os.path.isfile(source_path):
        signature.update({"kind": "file", "size": stat.st_size})
        return signature

    signature["kind"] = "directory"
    directories = []
    total_files = 0
    total_size = 0
    metadata_digest = hashlib.sha256()
    for current, dirnames, filenames in os.walk(source_path):
        dirnames.sort()
        filenames.sort()
        current_stat = os.stat(current)
        relative_dir = os.path.relpath(current, source_path).replace("\\", "/")
        directories.append({
            "path": relative_dir,
            "mtime_ns": current_stat.st_mtime_ns,
            "file_count": len(filenames),
        })
        total_files += len(filenames)
        for filename in filenames:
            file_path = os.path.join(current, filename)
            file_stat = os.stat(file_path)
            total_size += file_stat.st_size
            relative_file = (
                filename
                if relative_dir == "."
                else f"{relative_dir}/{filename}"
            )
            metadata_digest.update(
                f"{relative_file}\0{file_stat.st_size}\0"
                f"{file_stat.st_mtime_ns}\n".encode("utf-8")
            )
    signature["total_files"] = total_files
    signature["total_size"] = total_size
    signature["metadata_sha256"] = metadata_digest.hexdigest()
    signature["directories"] = directories
    return signature


def _build_manifest_spec(entries):
    payload = {
        "schema_version": _CACHE_SCHEMA_VERSION,
        "config": {
            "class_names": list(CONFIG.get("class_names", [])),
            "active_class_names": list(CONFIG.get("active_class_names", [])),
            "skip_classes": list(CONFIG.get("skip_classes", [])),
            "class_aliases": dict(CONFIG.get("class_aliases", {})),
        },
        "sources": [_source_signature(entry) for entry in entries],
    }
    payload["fingerprint"] = hashlib.sha256(
        _canonical_json(payload).encode("utf-8")
    ).hexdigest()
    return payload


def _read_manifest(root):
    path = os.path.join(root, _MANIFEST_NAME)
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _write_manifest(root, manifest):
    path = os.path.join(root, _MANIFEST_NAME)
    fd, temp_path = tempfile.mkstemp(
        prefix=f".{_MANIFEST_NAME}.",
        suffix=".tmp",
        dir=root,
    )
    os.close(fd)
    try:
        with open(temp_path, "w", encoding="utf-8") as file:
            json.dump(
                manifest,
                file,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            file.flush()
            os.fsync(file.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _validate_dataset_contract(root):
    """校验 ImageFolder 类别索引与配置完全一致。"""
    if not os.path.isdir(root):
        raise RuntimeError(f"数据目录不存在: {root}")

    dataset = ImageFolder(root)
    expected_classes = list(CONFIG.get("active_class_names", []))
    actual_classes = list(dataset.classes)
    if actual_classes != expected_classes:
        raise RuntimeError(
            "数据类别索引与配置不一致: "
            f"ImageFolder={actual_classes}, CONFIG={expected_classes}"
        )

    counts = np.bincount(dataset.targets, minlength=len(actual_classes))
    empty_classes = [
        class_name
        for class_name, count in zip(actual_classes, counts)
        if int(count) == 0
    ]
    if empty_classes:
        raise RuntimeError(f"以下类别没有可用图片: {empty_classes}")

    return {
        class_name: int(count)
        for class_name, count in zip(actual_classes, counts)
    }


def _merge_sources(destination, entries, dedup_index=None):
    """
    合并数据源到目标目录

    Args:
        destination: str — 目标目录
        entries: list[dict] — 数据源列表
        dedup_index: dict | None — {class: {sha256: True}} 去重索引，
                    为训练集构建时传入测试集索引，copy 时自动跳过重复图片
    """
    target_classes = CONFIG.get("class_names", [])
    skip_classes = CONFIG.get("skip_classes", [])
    total_files = 0
    dupes_skipped = 0

    for i, entry in enumerate(entries):
        src_dir = _resolve_src_dir(entry)
        if src_dir is None:
            continue

        class_map = entry["class_map"]
        label = os.path.basename(entry["path"])
        print(f"[{i + 1}/{len(entries)}] Merging: {label} -> {destination}")
        if class_map:
            print(f"       class_map: {class_map}")

        for src_label, files, dst_class_name in _iter_class_dirs(
                src_dir, class_map, target_classes, skip_classes,
        ):
            dst_class_dir = os.path.join(destination, dst_class_name)
            os.makedirs(dst_class_dir, exist_ok=True)

            cls_dedup = dedup_index.get(dst_class_name, {}) if dedup_index else None
            copied = 0
            for src_file in files:
                # 去重：对比测试集哈希索引（SHA-256）
                if cls_dedup:
                    h = hashlib.sha256(open(src_file, "rb").read()).hexdigest()
                    if h in cls_dedup:
                        dupes_skipped += 1
                        continue
                relative_path = os.path.relpath(
                    src_file,
                    src_dir,
                ).replace("\\", "/")
                source_key = (
                    f"{os.path.abspath(entry['path'])}\0{relative_path}"
                )
                token = hashlib.sha256(
                    source_key.encode("utf-8")
                ).hexdigest()[:16]
                stem, extension = os.path.splitext(
                    os.path.basename(src_file)
                )
                dst_file = os.path.join(
                    dst_class_dir,
                    f"{stem}__{token}{extension.lower()}",
                )
                if not os.path.exists(dst_file):
                    shutil.copy2(src_file, dst_file)
                    copied += 1

            if copied:
                arrow = (
                    f"->{dst_class_name}"
                    if not src_label.endswith(dst_class_name)
                    else ""
                )
                print(f"    {src_label} {arrow}: {copied} files".replace("  ", " "))
                total_files += copied

    existing_classes = sorted(
        name
        for name in os.listdir(destination)
        if os.path.isdir(os.path.join(destination, name))
    )
    summary = f"Dataset merge complete - {total_files} total files across {len(existing_classes)} classes: {existing_classes}"
    if dupes_skipped:
        summary += f" (dedup skipped {dupes_skipped} duplicate(s))"
    print(summary)


def _source_inventory(entries):
    """计算按现有合并规则应出现的逐类文件名集合。"""
    target_classes = CONFIG.get("class_names", [])
    skip_classes = CONFIG.get("skip_classes", [])
    inventory = {
        class_name: set()
        for class_name in CONFIG.get("active_class_names", [])
    }

    for entry in entries:
        src_dir = _resolve_src_dir(entry)
        if src_dir is None:
            continue
        for _, files, dst_class_name in _iter_class_dirs(
                src_dir,
                entry["class_map"],
                target_classes,
                skip_classes,
        ):
            destination_names = set()
            for path in files:
                relative_path = os.path.relpath(
                    path,
                    src_dir,
                ).replace("\\", "/")
                source_key = (
                    f"{os.path.abspath(entry['path'])}\0{relative_path}"
                )
                token = hashlib.sha256(
                    source_key.encode("utf-8")
                ).hexdigest()[:16]
                stem, extension = os.path.splitext(
                    os.path.basename(path)
                )
                destination_names.add(
                    f"{stem}__{token}{extension.lower()}"
                )
            inventory.setdefault(dst_class_name, set()).update(
                destination_names
            )
    return inventory


def _cache_inventory(root):
    inventory = {}
    for class_name in CONFIG.get("active_class_names", []):
        class_dir = os.path.join(root, class_name)
        if not os.path.isdir(class_dir):
            return None
        inventory[class_name] = {
            filename
            for filename in os.listdir(class_dir)
            if os.path.isfile(os.path.join(class_dir, filename))
        }
    return inventory


def _adopt_legacy_cache(root, entries, manifest_spec):
    """旧缓存与当前源完全匹配时，仅补写清单，避免无意义全量复制。"""
    try:
        counts = _validate_dataset_contract(root)
        if _cache_inventory(root) != _source_inventory(entries):
            return False
    except (RuntimeError, FileNotFoundError, OSError):
        return False

    manifest = dict(manifest_spec)
    manifest["class_counts"] = counts
    _write_manifest(root, manifest)
    print("[数据缓存] 旧缓存校验通过，已迁移为清单缓存")
    return True


def _replace_cache_directory(build_root, destination):
    """原子切换已验证缓存，失败时恢复原缓存。

    Windows 兼容：使用 shutil.move 替代 os.replace，避免目录锁导致的 PermissionError。
    先尝试快速 rename；失败后自动回退到 copytree 方案。
    """
    backup = None
    if os.path.exists(destination):
        backup = f"{destination}.backup-{os.getpid()}"
        suffix = 0
        while os.path.exists(backup):
            suffix += 1
            backup = f"{destination}.backup-{os.getpid()}-{suffix}"
        shutil.move(destination, backup)

    try:
        # 优先 try rename（同磁盘原子操作，毫秒级）
        # Windows 下偶尔因文件系统驱动锁住目标路径名而 PermissionError，
        # 此时自动回退到 copytree + rmtree（无重命名，无锁冲突）
        try:
            os.rename(build_root, destination)
        except OSError:
            shutil.copytree(build_root, destination)
            shutil.rmtree(build_root, ignore_errors=True)
    except Exception:
        if backup is not None and os.path.exists(backup) and not os.path.exists(destination):
            shutil.move(backup, destination)
        raise
    else:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)


def _prepare_test_data_roots():
    """
    解析测试数据源列表，为每个条目自动生成 class_map

    测试数据源不使用 "auto" 模式，直接从 config 的 test_data_roots 列表读取。
    每个条目可以是路径字符串或 {path, class_map} 字典。
    类名通过 class_aliases 自动映射。

    Returns:
        list[dict]: [{"path": ..., "class_map": {...}}, ...]
    """
    cfg = CONFIG
    raw = cfg.get("test_data_roots", [])
    if not raw:
        print("[test data] test_data_roots 为空，跳过测试集准备")
        return []

    target = cfg.get("class_names", [])
    aliases = cfg.get("class_aliases", {})

    entries = []
    for entry in raw:
        entry = _normalize_entry(entry)
        src_classes = _collect_entry_class_names(entry)
        auto_map = _auto_class_map(src_classes, target, aliases)
        if auto_map:
            entry["class_map"] = auto_map
        entries.append(entry)

    return entries


def create_dataloaders(
        data_root=None,
        test_root=None,
        img_size=None,
        batch_size=None,
        num_workers=None,
        val_crop_pct=1.0):
    """
    创建训练和验证 DataLoader

    训练集：来自 train_data_root（原始 weather_classification/）
    验证集：来自 test_data_roots（Kaggle 外部测试集）
    不再做随机切分 — 训练/测试数据源完全独立

    Args:
        data_root: str — 训练数据根目录（默认从 prepare_data() 获取）
        test_root: str — 测试数据根目录（默认从 prepare_test_data() 获取）
        img_size: int — 图片尺寸
        batch_size: int — 批次大小
        num_workers: int — 数据加载线程数

    Returns:
        tuple: (train_loader, val_loader, class_counts, class_names)
    """
    cfg = CONFIG
    train_root, test_root = _run_data_pipeline(data_root, test_root)
    size = img_size if img_size is not None else cfg["student_img_size"]
    bs = batch_size if batch_size is not None else cfg["kd_batch_size"]
    nw = num_workers if num_workers is not None else cfg["num_workers"]

    # 训练集
    train_dataset = ImageFolder(train_root, transform=get_train_transforms(
        size,
        random_erasing_prob=cfg.get("teacher_random_erasing_prob", 0.0),
    ))
    expected_classes = list(cfg.get("active_class_names", []))
    if train_dataset.classes != expected_classes:
        raise RuntimeError(
            "训练集类别索引与模型配置不一致: "
            f"dataset={train_dataset.classes}, CONFIG={expected_classes}"
        )
    num_classes = len(train_dataset.classes)
    class_counts = np.bincount(train_dataset.targets, minlength=num_classes)

    # 验证/测试集
    if test_root is None or not os.path.isdir(test_root):
        raise RuntimeError(
            "测试集不可用！请检查 config.test_data_roots 或数据源"
        )
    test_dataset = ImageFolder(
        test_root,
        transform=get_val_transforms(size, crop_pct=val_crop_pct),
    )
    if test_dataset.classes != expected_classes:
        raise RuntimeError(
            "测试集类别索引与模型配置不一致: "
            f"dataset={test_dataset.classes}, CONFIG={expected_classes}"
        )
    test_class_counts = np.bincount(test_dataset.targets, minlength=num_classes)

    prefetch = cfg.get("prefetch_factor", 2)
    train_loader = DataLoader(
        train_dataset, batch_size=bs, shuffle=True,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0,
        prefetch_factor=prefetch if nw > 0 else None,
        worker_init_fn=_seed_worker,
        generator=_make_generator(cfg["seed"]),
    )
    val_loader = DataLoader(
        test_dataset, batch_size=bs, shuffle=False,
        num_workers=nw, pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0,
        prefetch_factor=prefetch if nw > 0 else None,
        worker_init_fn=_seed_worker,
        generator=_make_generator(cfg["seed"] + 1),
    )

    class_names = train_dataset.classes
    print(f"Classes: {class_names}")
    print(f"Train distribution: {dict(zip(class_names, class_counts.astype(int)))}")
    print(f"Test  distribution: {dict(zip(class_names, test_class_counts.astype(int)))}")
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")

    return train_loader, val_loader, class_counts, class_names


# ============================================================
# 统一数据管线入口（使用 file_index 模块）
# ============================================================

_PIPELINE_DONE = None  # (train_root, test_root) 缓存


def _run_data_pipeline(train_root_override=None, test_root_override=None):
    """
    执行五步管线：build → split → balance → move → cleanup

    幂等：目录已存在且含文件时跳过管线
    """
    global _PIPELINE_DONE
    if _PIPELINE_DONE is not None:
        return _PIPELINE_DONE

    cfg = CONFIG
    train_root = train_root_override or os.path.join(
        _PROJECT_ROOT, cfg.get("train_writable_root", "_data/weather/train"))
    test_root = test_root_override or os.path.join(
        _PROJECT_ROOT, cfg.get("test_writable_root", "_data/weather/test"))

    # 快速路径：目标目录已存在且有文件 → 直接复用
    active = cfg["active_class_names"]
    train_ok = all(
        os.path.isdir(os.path.join(train_root, cls))
        and os.listdir(os.path.join(train_root, cls))
        for cls in active
    )
    test_ok = all(
        os.path.isdir(os.path.join(test_root, cls))
        and os.listdir(os.path.join(test_root, cls))
        for cls in active
    )
    if train_ok and test_ok:
        print("[pipeline] 目标目录已就绪，跳过重建")
        _PIPELINE_DONE = (train_root, test_root)
        return train_root, test_root

    from data.file_index import (
        build_index, split_lists, balance_lists, move_files, cleanup,
    )

    # [1] 扫描建指纹
    index = build_index()

    # [2] 分裂
    train_list, test_list = split_lists(index)

    # [3] 平衡
    train_list, test_list = balance_lists(index, train_list, test_list)

    # [4] 移动
    move_files(index, train_list, test_list, train_root, test_root)

    # [5] 清理
    cleanup()

    _PIPELINE_DONE = (train_root, test_root)
    return train_root, test_root


def prepare_all_data():
    """运行完整管线，返回 (train_root, test_root)"""
    return _run_data_pipeline()


# 向后兼容 — 旧脚本仍可调用 prepare_data() / prepare_test_data()
def prepare_data():
    """返回训练数据目录（向后兼容）"""
    train_root, _ = _run_data_pipeline()
    return train_root


def prepare_test_data():
    """返回测试数据目录（向后兼容）"""
    _, test_root = _run_data_pipeline()
    return test_root
