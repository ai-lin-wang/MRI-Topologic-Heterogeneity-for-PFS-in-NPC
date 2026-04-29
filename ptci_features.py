# -*- coding: utf-8 -*-

from collections import OrderedDict

import gudhi as gd
import numpy as np
import pandas as pd
from scipy.ndimage import label, generate_binary_structure

from utils.io_utils import crop_to_mask_bbox


def get_connected_components_3d(mask3d):
    """
    提取全部3D连通域，不丢弃任何肿瘤区域
    """
    mask3d = np.asarray(mask3d).astype(bool)
    if not np.any(mask3d):
        return []

    structure = generate_binary_structure(3, 3)  # 26-connectivity
    labeled, num = label(mask3d.astype(np.uint8), structure=structure)

    components = []
    for comp_id in range(1, num + 1):
        comp_mask = (labeled == comp_id)
        voxels = int(comp_mask.sum())
        components.append({
            "component_id": comp_id,
            "mask": comp_mask,
            "voxels": voxels
        })

    components.sort(key=lambda x: x["voxels"], reverse=True)
    return components


def summarize_persistence_intervals(
    intervals,
    death_cap,
    pers_min=0.0,
    exclude_essential=False,
    norm_factor=None
):
    rows = []

    if intervals is None or len(intervals) == 0:
        summary = {
            "count": 0,
            "sum_persistence": 0.0,
            "mean_persistence": 0.0,
            "max_persistence": 0.0,
            "top3_sum_persistence": 0.0
        }
        return summary, pd.DataFrame(rows)

    for birth, death in intervals:
        birth = float(birth)
        is_essential = bool(np.isinf(death))

        if exclude_essential and is_essential:
            continue

        death_eff = float(death_cap) if is_essential else float(death)
        persistence = death_eff - birth

        if persistence <= 0:
            continue
        if persistence < pers_min:
            continue

        row = {
            "birth": birth,
            "death": death_eff,
            "persistence": persistence,
            "is_essential": is_essential
        }
        if norm_factor is not None and norm_factor > 0:
            row["persistence_norm"] = float(persistence / norm_factor)

        rows.append(row)

    if len(rows) == 0:
        summary = {
            "count": 0,
            "sum_persistence": 0.0,
            "mean_persistence": 0.0,
            "max_persistence": 0.0,
            "top3_sum_persistence": 0.0
        }
        return summary, pd.DataFrame(rows)

    df = pd.DataFrame(rows).sort_values(by="persistence", ascending=False).reset_index(drop=True)
    pers_vals = df["persistence"].to_numpy(dtype=float)

    summary = {
        "count": int(len(df)),
        "sum_persistence": float(np.sum(pers_vals)),
        "mean_persistence": float(np.mean(pers_vals)),
        "max_persistence": float(np.max(pers_vals)),
        "top3_sum_persistence": float(np.sum(pers_vals[:3]))
    }
    return summary, df


def make_empty_core_features(fill_value=np.nan):
    return OrderedDict({
        "voxels": fill_value,
        "range": fill_value,
        "pers_min": fill_value,
        "H0_count": fill_value,
        "H1_count": fill_value,
        "H2_count": fill_value,
        "H0_sum_norm": fill_value,
        "H1_sum_norm": fill_value,
        "H2_sum_norm": fill_value,
        "H0_max_norm": fill_value,
        "H1_max_norm": fill_value,
        "H2_max_norm": fill_value,
        "H0_top3_norm": fill_value,
        "H1_top3_norm": fill_value,
        "H2_top3_norm": fill_value,
        "total_sum_norm": fill_value
    })


def make_zero_core_features():
    return make_empty_core_features(fill_value=0.0)


def classify_topology_pattern(
    total_burden,
    h0_ratio,
    h12_ratio,
    low_burden_thr=0.0,
    dominance_margin=0.10
):
    """
    NPC增强MRI下的表型标签：
    - topology_low
    - H0_dominant
    - H12_dominant
    - mixed_high
    """
    if not np.isfinite(total_burden):
        return "invalid"

    if total_burden <= low_burden_thr:
        return "topology_low"

    diff = h0_ratio - h12_ratio
    if diff >= dominance_margin:
        return "H0_dominant"
    if diff <= -dominance_margin:
        return "H12_dominant"
    return "mixed_high"


def add_npc_mri_dominance_features(
    features,
    h1_weight=1.0,
    h2_weight=1.15,
    dominance_power=1.4,
    low_burden_thr=0.0,
    dominance_margin=0.10,
    eps=1e-12
):
    """
    在原始PTCI特征基础上新增：
    - P0_burden, P1_burden, P2_burden
    - P12_burden
    - topology_total_burden
    - H0_dominance_ratio, H12_dominance_ratio
    - TFDI
    - TCRI
    - topology_pattern
    """
    f = OrderedDict(features)

    p0 = f.get("H0_sum_norm", np.nan)
    p1 = f.get("H1_sum_norm", np.nan)
    p2 = f.get("H2_sum_norm", np.nan)

    if not (np.isfinite(p0) and np.isfinite(p1) and np.isfinite(p2)):
        f["P0_burden"] = np.nan
        f["P1_burden"] = np.nan
        f["P2_burden"] = np.nan
        f["P12_burden"] = np.nan
        f["topology_total_burden"] = np.nan
        f["H0_dominance_ratio"] = np.nan
        f["H12_dominance_ratio"] = np.nan
        f["H0_minus_H12_ratio"] = np.nan
        f["TFDI"] = np.nan
        f["TCRI"] = np.nan
        f["topology_pattern"] = "invalid"
        return f

    p12 = float(h1_weight * p1 + h2_weight * p2)
    total = float(p0 + p12)

    if total <= eps:
        h0_ratio = 0.0
        h12_ratio = 0.0
        tfdi = 0.0
        tcri = 0.0
    else:
        h0_ratio = float(p0 / (total + eps))
        h12_ratio = float(p12 / (total + eps))
        tfdi = float(total * (h0_ratio ** dominance_power))
        tcri = float(total * (h12_ratio ** dominance_power))

    f["P0_burden"] = float(p0)
    f["P1_burden"] = float(p1)
    f["P2_burden"] = float(p2)
    f["P12_burden"] = float(p12)
    f["topology_total_burden"] = float(total)
    f["H0_dominance_ratio"] = float(h0_ratio)
    f["H12_dominance_ratio"] = float(h12_ratio)
    f["H0_minus_H12_ratio"] = float(h0_ratio - h12_ratio)
    f["TFDI"] = float(tfdi)
    f["TCRI"] = float(tcri)
    f["topology_pattern"] = classify_topology_pattern(
        total_burden=total,
        h0_ratio=h0_ratio,
        h12_ratio=h12_ratio,
        low_burden_thr=low_burden_thr,
        dominance_margin=dominance_margin
    )
    return f


def compute_ptci_core_gudhi(
    image3d,
    mask3d,
    margin=1,
    min_persistence_ratio=0.02,      # NPC增强MRI默认更高
    min_persistence_abs=None,
    exclude_essential_h0=True,
    return_interval_tables=False,
    h1_weight=1.0,
    h2_weight=1.15,                  # NPC增强MRI下仅温和上调H2
    dominance_power=1.4,             # 比肺CT更温和
    low_burden_thr=0.0,
    dominance_margin=0.10
):
    """
    对输入 mask 对应的 ROI 整体做一次 GUDHI 拓扑提取
    适配鼻咽癌增强MRI的推荐默认参数
    """
    mask3d = np.asarray(mask3d).astype(bool)

    if not np.any(mask3d):
        features = make_empty_core_features(fill_value=np.nan)
        features = add_npc_mri_dominance_features(
            features,
            h1_weight=h1_weight,
            h2_weight=h2_weight,
            dominance_power=dominance_power,
            low_burden_thr=low_burden_thr,
            dominance_margin=dominance_margin
        )
        if return_interval_tables:
            return features, {"H0": pd.DataFrame(), "H1": pd.DataFrame(), "H2": pd.DataFrame()}
        return features

    img_crop, mask_crop, _ = crop_to_mask_bbox(image3d, mask3d, margin=margin)

    omega = int(mask_crop.sum())
    if omega == 0:
        features = make_zero_core_features()
        features["voxels"] = 0
        features["range"] = 0.0
        features["pers_min"] = 0.0
        features = add_npc_mri_dominance_features(
            features,
            h1_weight=h1_weight,
            h2_weight=h2_weight,
            dominance_power=dominance_power,
            low_burden_thr=low_burden_thr,
            dominance_margin=dominance_margin
        )
        if return_interval_tables:
            return features, {"H0": pd.DataFrame(), "H1": pd.DataFrame(), "H2": pd.DataFrame()}
        return features

    roi_vals = img_crop[mask_crop].astype(np.float64)
    t_min = float(np.min(roi_vals))
    t_max = float(np.max(roi_vals))
    value_range = float(t_max - t_min)

    if value_range <= 1e-12:
        features = make_zero_core_features()
        features["voxels"] = omega
        features["range"] = value_range
        features["pers_min"] = 0.0
        features = add_npc_mri_dominance_features(
            features,
            h1_weight=h1_weight,
            h2_weight=h2_weight,
            dominance_power=dominance_power,
            low_burden_thr=low_burden_thr,
            dominance_margin=dominance_margin
        )
        if return_interval_tables:
            return features, {"H0": pd.DataFrame(), "H1": pd.DataFrame(), "H2": pd.DataFrame()}
        return features

    eps = max(1e-6, 1e-6 * max(1.0, abs(t_min), abs(t_max)))

    vol = img_crop.astype(np.float64).copy()
    vol[~mask_crop] = t_min - eps

    neg_vol = -vol

    cc = gd.CubicalComplex(top_dimensional_cells=neg_vol)
    cc.persistence(homology_coeff_field=2, min_persistence=0.0)

    death_cap = -t_min

    if min_persistence_abs is None:
        pers_min = float(min_persistence_ratio * value_range)
    else:
        pers_min = float(max(min_persistence_abs, min_persistence_ratio * value_range))

    norm_factor = float(omega * value_range)

    h0_intervals = cc.persistence_intervals_in_dimension(0)
    h1_intervals = cc.persistence_intervals_in_dimension(1)
    h2_intervals = cc.persistence_intervals_in_dimension(2)

    h0_summary, h0_df = summarize_persistence_intervals(
        h0_intervals,
        death_cap=death_cap,
        pers_min=pers_min,
        exclude_essential=exclude_essential_h0,
        norm_factor=norm_factor
    )
    h1_summary, h1_df = summarize_persistence_intervals(
        h1_intervals,
        death_cap=death_cap,
        pers_min=pers_min,
        exclude_essential=False,
        norm_factor=norm_factor
    )
    h2_summary, h2_df = summarize_persistence_intervals(
        h2_intervals,
        death_cap=death_cap,
        pers_min=pers_min,
        exclude_essential=False,
        norm_factor=norm_factor
    )

    features = OrderedDict({
        "voxels": omega,
        "range": value_range,
        "pers_min": pers_min,

        "H0_count": h0_summary["count"],
        "H1_count": h1_summary["count"],
        "H2_count": h2_summary["count"],

        "H0_sum_norm": h0_summary["sum_persistence"] / norm_factor,
        "H1_sum_norm": h1_summary["sum_persistence"] / norm_factor,
        "H2_sum_norm": h2_summary["sum_persistence"] / norm_factor,

        "H0_max_norm": h0_summary["max_persistence"] / norm_factor,
        "H1_max_norm": h1_summary["max_persistence"] / norm_factor,
        "H2_max_norm": h2_summary["max_persistence"] / norm_factor,

        "H0_top3_norm": h0_summary["top3_sum_persistence"] / norm_factor,
        "H1_top3_norm": h1_summary["top3_sum_persistence"] / norm_factor,
        "H2_top3_norm": h2_summary["top3_sum_persistence"] / norm_factor,
    })

    # 保留原始总量，兼容旧版
    features["total_sum_norm"] = (
        features["H0_sum_norm"] + features["H1_sum_norm"] + features["H2_sum_norm"]
    )

    # 新增NPC MRI主导型特征
    features = add_npc_mri_dominance_features(
        features,
        h1_weight=h1_weight,
        h2_weight=h2_weight,
        dominance_power=dominance_power,
        low_burden_thr=low_burden_thr,
        dominance_margin=dominance_margin
    )

    if return_interval_tables:
        if len(h0_df) > 0:
            h0_df.insert(0, "dim", 0)
        if len(h1_df) > 0:
            h1_df.insert(0, "dim", 1)
        if len(h2_df) > 0:
            h2_df.insert(0, "dim", 2)
        return features, {"H0": h0_df, "H1": h1_df, "H2": h2_df}

    return features


def compute_ptci_gudhi_multiregion(
    image3d,
    mask3d,
    margin=1,
    min_persistence_ratio=0.02,
    min_persistence_abs=None,
    exclude_essential_h0=True,
    return_interval_tables=False,
    h1_weight=1.0,
    h2_weight=1.15,
    dominance_power=1.4,
    low_burden_thr=0.0,
    dominance_margin=0.10
):
    """
    多区域版 PTCI：
    1. union 级拓扑
    2. component 级逐个拓扑
    3. component 级聚合
    4. 新增NPC MRI专用主导型特征
    """
    mask3d = np.asarray(mask3d).astype(bool)

    components = get_connected_components_3d(mask3d)
    comp_sizes = np.array([c["voxels"] for c in components], dtype=np.float64)

    out = OrderedDict()
    out["PTCI_num_components"] = int(len(components))

    if len(comp_sizes) == 0 or comp_sizes.sum() <= 0:
        out["PTCI_largest_component_ratio"] = np.nan
        out["PTCI_component_size_entropy"] = np.nan

        union_features = compute_ptci_core_gudhi(
            image3d=image3d,
            mask3d=mask3d,
            margin=margin,
            min_persistence_ratio=min_persistence_ratio,
            min_persistence_abs=min_persistence_abs,
            exclude_essential_h0=exclude_essential_h0,
            return_interval_tables=False,
            h1_weight=h1_weight,
            h2_weight=h2_weight,
            dominance_power=dominance_power,
            low_burden_thr=low_burden_thr,
            dominance_margin=dominance_margin
        )
        for k, v in union_features.items():
            out[f"PTCI_union_{k}"] = v

        if return_interval_tables:
            payload = {
                "union_tables": {
                    "union_H0": pd.DataFrame(),
                    "union_H1": pd.DataFrame(),
                    "union_H2": pd.DataFrame()
                },
                "component_intervals": pd.DataFrame(),
                "component_summary": pd.DataFrame()
            }
            return out, payload
        return out

    out["PTCI_largest_component_ratio"] = float(comp_sizes.max() / comp_sizes.sum())

    if len(comp_sizes) == 1:
        out["PTCI_component_size_entropy"] = 0.0
    else:
        p = comp_sizes / comp_sizes.sum()
        out["PTCI_component_size_entropy"] = float(
            -np.sum(p * np.log(p + 1e-12)) / np.log(len(p))
        )

    union_result = compute_ptci_core_gudhi(
        image3d=image3d,
        mask3d=mask3d,
        margin=margin,
        min_persistence_ratio=min_persistence_ratio,
        min_persistence_abs=min_persistence_abs,
        exclude_essential_h0=exclude_essential_h0,
        return_interval_tables=return_interval_tables,
        h1_weight=h1_weight,
        h2_weight=h2_weight,
        dominance_power=dominance_power,
        low_burden_thr=low_burden_thr,
        dominance_margin=dominance_margin
    )

    if return_interval_tables:
        union_features, union_tables = union_result
    else:
        union_features = union_result
        union_tables = None

    for k, v in union_features.items():
        out[f"PTCI_union_{k}"] = v

    comp_rows = []
    comp_interval_rows = []

    for rank, comp in enumerate(components, start=1):
        comp_result = compute_ptci_core_gudhi(
            image3d=image3d,
            mask3d=comp["mask"],
            margin=margin,
            min_persistence_ratio=min_persistence_ratio,
            min_persistence_abs=min_persistence_abs,
            exclude_essential_h0=exclude_essential_h0,
            return_interval_tables=return_interval_tables,
            h1_weight=h1_weight,
            h2_weight=h2_weight,
            dominance_power=dominance_power,
            low_burden_thr=low_burden_thr,
            dominance_margin=dominance_margin
        )

        if return_interval_tables:
            comp_features, comp_tables = comp_result
        else:
            comp_features = comp_result
            comp_tables = None

        row = OrderedDict({
            "component_rank": rank,
            "component_id": comp["component_id"],
            "component_voxels": comp["voxels"]
        })
        row.update(comp_features)
        comp_rows.append(row)

        if return_interval_tables and comp_tables is not None:
            for dim_name, df_dim in comp_tables.items():
                if df_dim is not None and len(df_dim) > 0:
                    tmp = df_dim.copy()
                    tmp.insert(0, "component_rank", rank)
                    tmp.insert(1, "component_id", comp["component_id"])
                    tmp.insert(2, "component_voxels", comp["voxels"])
                    tmp.insert(3, "dim_name", dim_name)
                    tmp.insert(4, "feature_index", np.arange(1, len(tmp) + 1))
                    comp_interval_rows.append(tmp)

    comp_df = pd.DataFrame(comp_rows)

    weights = comp_df["component_voxels"].to_numpy(dtype=np.float64)
    weights = weights / weights.sum()

    agg_cols = [
        "H0_count", "H1_count", "H2_count",
        "H0_sum_norm", "H1_sum_norm", "H2_sum_norm",
        "H0_max_norm", "H1_max_norm", "H2_max_norm",
        "H0_top3_norm", "H1_top3_norm", "H2_top3_norm",
        "total_sum_norm",
        "P0_burden", "P1_burden", "P2_burden",
        "P12_burden", "topology_total_burden",
        "H0_dominance_ratio", "H12_dominance_ratio", "H0_minus_H12_ratio",
        "TFDI", "TCRI"
    ]

    for col in agg_cols:
        vals = comp_df[col].fillna(0).to_numpy(dtype=np.float64)
        out[f"PTCI_comp_{col}_mean"] = float(np.mean(vals))
        out[f"PTCI_comp_{col}_wmean"] = float(np.sum(vals * weights))
        out[f"PTCI_comp_{col}_max"] = float(np.max(vals))
        out[f"PTCI_comp_{col}_sum"] = float(np.sum(vals))

    if "topology_pattern" in comp_df.columns:
        patterns = ["topology_low", "H0_dominant", "H12_dominant", "mixed_high", "invalid"]
        vc = comp_df["topology_pattern"].value_counts(dropna=False).to_dict()
        n_comp = max(len(comp_df), 1)
        for ptn in patterns:
            cnt = int(vc.get(ptn, 0))
            out[f"PTCI_comp_pattern_{ptn}_count"] = cnt
            out[f"PTCI_comp_pattern_{ptn}_ratio"] = float(cnt / n_comp)

    if return_interval_tables:
        union_interval_tables = {
            "union_H0": union_tables["H0"] if union_tables else pd.DataFrame(),
            "union_H1": union_tables["H1"] if union_tables else pd.DataFrame(),
            "union_H2": union_tables["H2"] if union_tables else pd.DataFrame(),
        }

        comp_interval_df = (
            pd.concat(comp_interval_rows, axis=0, ignore_index=True)
            if len(comp_interval_rows) > 0 else pd.DataFrame()
        )

        payload = {
            "union_tables": union_interval_tables,
            "component_intervals": comp_interval_df,
            "component_summary": comp_df
        }
        return out, payload

    return out