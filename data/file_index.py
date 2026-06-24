# ============ data/file_index.py ============
"""数据集索引驱动管线：扫描 → 分裂 → 平衡 → 移动 → 清理

全程基于 .skyeye_index.json 索引文件，SHA-256 只算一次。
每张图片记录处理状态（ok / skip_class / skip_dup）。
"""

import hashlib
import json
import math
import os
import random
import shutil
import tempfile
import zipfile
from collections import Counter

from config import CONFIG

# ---- 常量 ----
_SKYEYE_INDEX = ".skyeye_index.json"
_TMP = "_data/tmp"
_SCHEMA_VERSION = 1

# ---- 辅助：从 dataset.py 借用 ----
from data.dataset import (
    _resolve_src_dir,
    _auto_class_map,
    _collect_entry_class_names,
    _iter_class_dirs,
    _normalize_entry,
)


def _scrub(name):
    """源路径 → 合法目录名"""
    base = os.path.basename(name)
    if base.lower().endswith(".zip"):
        base = base[:-4]
    # 去除 hash 前缀（如 69f46e75...-69e0f1d5...）
    if "-" in base and len(base.split("-")[0]) >= 32:
        base = base.split("-", 1)[1] if base.split("-", 1)[1] else base
    return base


def _source_name(entry):
    """从 normalized entry 生成源名称"""
    return _scrub(entry["path"])


def _read_index(path):
    """读取索引缓存"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def _write_index(path, data):
    """原子写入索引"""
    fd, tmp = tempfile.mkstemp(prefix=".skyeye_index.", dir=os.path.dirname(path))
    os.close(fd)
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _source_files(entry):
    """
    枚举数据源中所有文件，返回 [(src_path, rel_name, class_name), ...]

    rel_name 格式: <source>/<class>/<filename>
    """
    src_dir = _resolve_src_dir(entry)
    if src_dir is None:
        return []

    class_map = entry["class_map"]
    target = CONFIG.get("class_names", [])
    skip = CONFIG.get("skip_classes", [])
    source = _source_name(entry)

    results = []
    for _, files, dst_cls in _iter_class_dirs(
        src_dir, class_map, target, skip,
    ):
        cls_dir_name = dst_cls  # 映射后的标准类名
        for f in files:
            filename = os.path.basename(f)
            rel = f"{source}/{cls_dir_name}/{filename}"
            results.append((f, rel, cls_dir_name))
    return results


# ============================================================
# [1] BUILD — 展开 + 指纹扫描
# ============================================================

def build_index(cache_path=None):
    """
    扫描所有数据源，copy 到 _data/tmp/，计算 SHA-256 指纹

    先检查 .skyeye_index.json 缓存（源文件变化检测）。
    缓存命中 → 直接返回索引。

    Returns:
        dict: {file_rel: {sha256, size, source, class, status}}
    """
    if cache_path is None:
        cache_path = os.path.join(_TMP, "..", _SKYEYE_INDEX)
        cache_path = os.path.abspath(cache_path)

    # ——— 收集所有源 ———
    from data.dataset import _get_data_roots, _prepare_test_data_roots
    train_entries = _get_data_roots(verbose=False)
    test_entries = _prepare_test_data_roots()
    all_entries = train_entries + test_entries
    # 标记来源类型
    test_source_names = {_source_name(e) for e in test_entries}

    # ——— 生成源签名 (用于缓存校验) ———
    # 签名 = hash(源路径 + 文件数量 + zip mtime/size 或 目录总文件数)
    # 不用逐文件 stat 避免 zip 解压后 mtime 变化导致缓存失效
    sig_parts = []
    for e in all_entries:
        src_path = os.path.abspath(e["path"])
        name = _source_name(e)
        class_map = e.get("class_map", {})
        is_zip = os.path.isfile(src_path) and src_path.lower().endswith(".zip")
        if is_zip:
            st = os.stat(src_path)
            sig_parts.append(f"ZIP:{name}:{st.st_size}:{st.st_mtime_ns}")
        else:
            src_dir = _resolve_src_dir(e)
            if src_dir is None:
                continue
            # 只用目录 mtime 做快速签名（datasets/ 只读，内容不变则 mtime 不变）
            st = os.stat(src_dir)
            sig_parts.append(f"DIR:{name}:{st.st_mtime_ns}")
    # 混入 config
    sig_parts.append(f"CONFIG:{CONFIG.get('class_names')}:{CONFIG.get('skip_classes')}:{CONFIG.get('test_data_roots')}")
    sig = hashlib.sha256("\n".join(sig_parts).encode("utf-8")).hexdigest()

    # ——— 检查缓存 ———
    cached = _read_index(cache_path)
    if cached and cached.get("fingerprint") == sig and cached.get("schema") == _SCHEMA_VERSION:
        print("[index] 缓存命中，跳过扫描")
        return cached["files"]

    print("[index] 开始扫描全部数据源…")

    # ——— 清旧缓存 ———
    if os.path.exists(cache_path):
        os.remove(cache_path)

    # ——— 清理+重建 tmp ———
    tmp_dir = os.path.abspath(_TMP)
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)

    index = {}
    dup_check = {}  # sha256 → [rel, ...]  用于同源内去重

    for e in all_entries:
        source = _source_name(e)
        is_test = source in test_source_names
        src_dir = _resolve_src_dir(e)
        if src_dir is None:
            continue

        src_files = _source_files(e)
        total = len(src_files)
        done = 0

        for src_path, rel, cls in src_files:
            # ——— Copy 到 tmp ———
            dst_dir = os.path.join(tmp_dir, source, cls)
            os.makedirs(dst_dir, exist_ok=True)
            dst_file = os.path.join(dst_dir, os.path.basename(src_path))
            if not os.path.exists(dst_file):
                shutil.copy2(src_path, dst_file)

            # ——— 计算 SHA-256（仅一次！） ———
            sz = os.path.getsize(src_path)
            h = hashlib.sha256(open(src_path, "rb").read()).hexdigest()

            # ——— 去重检查 ———
            # 规则：同一 sha256 在不同源出现 → 测试源优先保留
            #  - 测试图出现 → 覆盖之前训练源的同 hash 条目
            #  - 训练图出现且 hash 已被测试占用 → skip_dup_cross
            #  - 同源内重复 → skip_dup_train / skip_dup
            status = "ok"
            if h in dup_check:
                prev_rel = dup_check[h]
                prev_info = index.get(prev_rel, {})
                prev_is_test = prev_info.get("is_test_source", False)
                if is_test and not prev_is_test:
                    # 测试图覆盖训练图：回退训练图状态，测试图保留
                    prev_info["status"] = "skip_dup_cross"
                    dup_check[h] = rel
                elif not is_test and prev_is_test:
                    # 训练图与已有测试图重复 → 直接跳过
                    status = "skip_dup_cross"
                else:
                    # 同源或同侧重复
                    status = "skip_dup" if is_test else "skip_dup_train"
            else:
                dup_check[h] = rel

            index[rel] = {
                "sha256": h,
                "size": sz,
                "source": source,
                "class": cls,
                "is_test_source": is_test,
                "status": status,
            }

            done += 1
            if done % 1000 == 0:
                print(f"  {source}: {done}/{total}")

        stats = Counter(info["status"] for rel, info in index.items() if info["source"] == source)
        print(f"  {source}: {done}/{total} (status: {dict(stats)})")

    # 标记不在 active_class_names 的文件
    active = set(CONFIG["active_class_names"])
    for rel, info in index.items():
        if info["class"] not in active and info["status"] == "ok":
            info["status"] = "skip_class"

    # ——— 写缓存 ———
    cache_data = {
        "schema": _SCHEMA_VERSION,
        "fingerprint": sig,
        "files": index,
    }
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    _write_index(cache_path, cache_data)
    print(f"[index] 扫描完成: {len(index)} 文件, 缓存 → {cache_path}")
    return index


# ============================================================
# [2] SPLIT — 按源名分成 train_list / test_list
# ============================================================

def split_lists(index):
    """
    从索引分出 train_list 和 test_list

    test_list: is_test_source=True 且 status='ok'
    train_list: is_test_source=False 且 status='ok'
    """
    test_list = []
    train_list = []

    for rel, info in index.items():
        if info["status"] != "ok":
            continue
        if info["is_test_source"]:
            test_list.append(rel)
        else:
            train_list.append(rel)

    print(f"[split] train={len(train_list)}, test={len(test_list)}")
    return train_list, test_list


# ============================================================
# [3] BALANCE — 测试集补充到 15%，同时从 train_list 删除
# ============================================================

def balance_lists(index, train_list, test_list, ratio=0.15):
    """
    测试集不足 ratio → 从 train_list 抽样移入 test_list

    取整规则：
    - 测试集每类目标数向上取整到 100（ceil）
    - 训练集每类目标数向下取整到 100（floor）
    - 多余文件直接从列表中删除

    ⚠️ 同时从 train_list 删除被选中的条目（in-place 修改）

    Returns:
        (train_list, test_list)  # 原地修改后的引用
    """
    total = len(train_list) + len(test_list)
    current = len(test_list)
    target_total = int(total * ratio)

    # 按类别分组
    class_buckets = {}
    for rel in train_list:
        cls = index[rel]["class"]
        class_buckets.setdefault(cls, []).append(rel)

    per_class_total = Counter()
    for rel in train_list + test_list:
        per_class_total[index[rel]["class"]] += 1

    rng = random.Random(CONFIG["seed"])
    moves = []
    drops = []  # 取整后多余的文件

    for cls in sorted(class_buckets.keys()):
        cls_total = per_class_total[cls]
        cls_test_current = sum(1 for rel in test_list if index[rel]["class"] == cls)
        cls_train_current = len(class_buckets.get(cls, []))

        # 精确目标
        cls_test_exact = max(cls_test_current, int(cls_total * ratio))

        # 取整：测试向上、训练向下
        cls_test_ceil = math.ceil(cls_test_exact / 100) * 100
        cls_train_floor = math.floor((cls_total - cls_test_ceil) / 100) * 100

        # 溢出检查
        if cls_train_floor + cls_test_ceil > cls_total:
            cls_train_floor = cls_total - cls_test_ceil
        if cls_train_floor < 0:
            cls_train_floor = 0

        # 测试需要补充的数量
        shortage = cls_test_ceil - cls_test_current
        if shortage > 0 and cls_train_current > 0:
            take = min(shortage, cls_train_current)
            selected = rng.sample(class_buckets[cls], take)
            moves.extend(selected)
            # 从 bucket 移除已选
            remaining = [r for r in class_buckets[cls] if r not in set(selected)]
            class_buckets[cls] = remaining
        else:
            remaining = class_buckets[cls]

        # 训练集剩余文件取整后多余的直接丢弃
        train_after_move = len(remaining)
        if train_after_move > cls_train_floor:
            drop_n = train_after_move - cls_train_floor
            dropped = rng.sample(remaining, drop_n)
            drops.extend(dropped)
            remaining = [r for r in remaining if r not in set(dropped)]

        class_buckets[cls] = remaining

    # 汇总 train_list
    train_list[:] = [rel for bucket in class_buckets.values() for rel in bucket]
    test_list.extend(moves)

    # 标记丢弃的文件
    for rel in drops:
        index[rel]["status"] = "skip_round"

    # 统计
    new_test = len(test_list)
    new_train = len(train_list)
    print(f"[balance] test={current} → {new_test}, train → {new_train}")
    print(f"  test ratio: {new_test}/{new_test+new_train} = {new_test/(new_test+new_train)*100:.1f}%")
    if moves:
        move_counts = Counter(index[rel]["class"] for rel in moves)
        for cls, n in sorted(move_counts.items()):
            print(f"  supplement {cls}: +{n}")
    if drops:
        drop_counts = Counter(index[rel]["class"] for rel in drops)
        for cls, n in sorted(drop_counts.items()):
            print(f"  dropped {cls}: {n}")

    return train_list, test_list


# ============================================================
# [4] MOVE — 按列表移动文件到最终目录
# ============================================================

def move_files(index, train_list, test_list, train_root, test_root):
    """
    从 _data/tmp/ 移动文件到 train/ 和 test/ 目录
    """
    tmp_dir = os.path.abspath(_TMP)

    # 清目标目录
    for root in [train_root, test_root]:
        if os.path.isdir(root):
            shutil.rmtree(root, ignore_errors=True)
    for cls in CONFIG["active_class_names"]:
        os.makedirs(os.path.join(train_root, cls), exist_ok=True)
        os.makedirs(os.path.join(test_root, cls), exist_ok=True)

    def _do_move(file_list, dst_root):
        count = 0
        for rel in file_list:
            info = index[rel]
            cls = info["class"]
            # 源文件在 tmp 下的路径
            # rel 格式: <source>/<class>/<filename>
            src = os.path.join(tmp_dir, rel)
            # 目标文件名：加 sha256 前 8 位防冲突
            h8 = info["sha256"][:8]
            stem, ext = os.path.splitext(os.path.basename(rel))
            dst = os.path.join(dst_root, cls, f"{stem}_{h8}{ext.lower()}")
            if os.path.exists(src):
                shutil.move(src, dst)
                count += 1
        return count

    train_moved = _do_move(train_list, train_root)
    test_moved = _do_move(test_list, test_root)

    # 统计
    train_counts = Counter(index[rel]["class"] for rel in train_list)
    test_counts = Counter(index[rel]["class"] for rel in test_list)
    print(f"[move] train: {train_moved} files → {dict(train_counts)}")
    print(f"[move] test:  {test_moved} files → {dict(test_counts)}")

    # 写 summary manifest 到各目录
    for root, counts, lst in [
        (train_root, train_counts, train_list),
        (test_root, test_counts, test_list),
    ]:
        manifest = {
            "schema": 1,
            "total": sum(counts.values()),
            "class_counts": dict(counts),
            "sources": list(set(index[rel]["source"] for rel in lst)),
        }
        import json
        path = os.path.join(root, ".manifest.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False, indent=2)
    print("[manifest] summary manifests written to train/ and test/")

    return train_counts, test_counts


# ============================================================
# [5] CLEANUP
# ============================================================

def cleanup():
    """删除 _data/tmp/ 临时目录"""
    tmp_dir = os.path.abspath(_TMP)
    if os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print("[cleanup] 已删除 _data/tmp/")
