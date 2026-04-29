# -*- coding: utf-8 -*-

import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

try:
    import SimpleITK as sitk
    from radiomics import featureextractor
    _HAS_RADIOMICS = True
    _IMPORT_ERROR = None
except Exception as e:  # pragma: no cover
    sitk = None
    featureextractor = None
    _HAS_RADIOMICS = False
    _IMPORT_ERROR = e


FEATURE_GROUP_PREFIXES = {
    "first": "original_firstorder",
    "shape": "original_shape",
    "glcm": "original_glcm",
    "gldm": "original_gldm",
    "glrlm": "original_glrlm",
    "glszm": "original_glszm",
    "ngtdm": "original_ngtdm",
}

DEFAULT_GROUPS_2D = ("first", "shape", "glcm", "gldm", "glrlm", "glszm", "ngtdm")
DEFAULT_GROUPS_3D = ("first", "glcm", "gldm", "glrlm", "glszm", "ngtdm")


def _check_dependencies():
    if not _HAS_RADIOMICS:
        raise ImportError(
            "cluster_features requires SimpleITK and pyradiomics. "
            f"Original import error: {_IMPORT_ERROR}"
        )


_INTERP_MAP = {
    "sitkNearestNeighbor": lambda: sitk.sitkNearestNeighbor,
    "sitkLinear": lambda: sitk.sitkLinear,
    "sitkBSpline": lambda: sitk.sitkBSpline,
}


def get_sitk_interpolator(name):
    _check_dependencies()
    if isinstance(name, int):
        return name
    if name not in _INTERP_MAP:
        raise ValueError(f"Unsupported interpolator: {name}")
    return _INTERP_MAP[name]()


def resolve_target_spacing(original_spacing_xyz, target_spacing_xyz):
    if target_spacing_xyz is None:
        return tuple(float(v) for v in original_spacing_xyz)

    out = []
    for orig, tgt in zip(original_spacing_xyz, target_spacing_xyz):
        if float(tgt) == 0:
            out.append(float(orig))
        else:
            out.append(float(tgt))
    return tuple(out)


def resample_sitk_image_and_mask(image_sitk, mask_sitk, target_spacing_xyz=None, image_interpolator="sitkBSpline"):
    _check_dependencies()
    if target_spacing_xyz is None:
        return image_sitk, mask_sitk, tuple(float(v) for v in image_sitk.GetSpacing())

    orig_spacing = image_sitk.GetSpacing()
    orig_size = image_sitk.GetSize()
    target_spacing = resolve_target_spacing(orig_spacing, target_spacing_xyz)

    new_size = [
        max(1, int(round(orig_size[i] * orig_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]

    common = dict(
        size=new_size,
        outputOrigin=image_sitk.GetOrigin(),
        outputSpacing=target_spacing,
        outputDirection=image_sitk.GetDirection(),
    )

    img_resampled = sitk.Resample(
        image_sitk,
        interpolator=get_sitk_interpolator(image_interpolator),
        defaultPixelValue=float(sitk.GetArrayViewFromImage(image_sitk).min()),
        **common,
    )
    mask_resampled = sitk.Resample(
        sitk.Cast(mask_sitk > 0, sitk.sitkUInt8),
        interpolator=sitk.sitkNearestNeighbor,
        defaultPixelValue=0,
        **common,
    )
    return img_resampled, mask_resampled, tuple(float(v) for v in target_spacing)


def load_preprocessed_image_mask_for_tlcrh_tsh(
    image_path,
    mask_path,
    label_value=1,
    target_spacing_xyz=None,
    image_interpolator="sitkBSpline",
):
    _check_dependencies()
    image_sitk = sitk.ReadImage(image_path)
    mask_sitk = sitk.ReadImage(mask_path)
    mask_sitk = sitk.Cast(mask_sitk == int(label_value), sitk.sitkUInt8)

    image_sitk, mask_sitk, spacing_xyz = resample_sitk_image_and_mask(
        image_sitk=image_sitk,
        mask_sitk=mask_sitk,
        target_spacing_xyz=target_spacing_xyz,
        image_interpolator=image_interpolator,
    )

    image3d = sitk.GetArrayFromImage(image_sitk).astype(np.float32)
    mask3d = sitk.GetArrayFromImage(mask_sitk).astype(bool)
    return image3d, mask3d, spacing_xyz


def zscore_normalize_within_mask(image3d, mask3d, eps=1e-8):
    image3d = image3d.astype(np.float32, copy=True)
    vals = image3d[mask3d > 0]
    if vals.size == 0:
        return image3d
    mu = float(vals.mean())
    sigma = float(vals.std())
    if sigma < eps:
        image3d[mask3d > 0] = image3d[mask3d > 0] - mu
    else:
        image3d[mask3d > 0] = (image3d[mask3d > 0] - mu) / sigma
    return image3d


def get_largest_slice(image3d, mask3d):
    if image3d.ndim != 3 or mask3d.ndim != 3:
        raise ValueError("get_largest_slice expects 3D image and 3D mask.")
    slice_areas = np.sum(mask3d > 0, axis=(1, 2))
    if slice_areas.max() <= 0:
        raise ValueError("Mask is empty.")
    z = int(np.argmax(slice_areas))
    return image3d[z], mask3d[z], z


def locate_roi(arr, mask, padding=2):
    if arr.shape != mask.shape:
        raise ValueError("Image and mask shapes do not match.")
    coords = np.where(mask > 0)
    if len(coords[0]) == 0:
        raise ValueError("Mask is empty.")

    slices = []
    for axis in range(mask.ndim):
        lo = max(0, int(np.min(coords[axis])) - padding)
        hi = min(mask.shape[axis], int(np.max(coords[axis])) + padding + 1)
        slices.append(slice(lo, hi))

    crop = tuple(slices)
    return arr[crop], mask[crop], crop


def build_local_mask_2d(shape_2d, p, q, radius):
    local_mask = np.zeros(shape_2d, dtype=np.uint8)
    r0 = max(0, p - radius)
    r1 = min(shape_2d[0], p + radius + 1)
    c0 = max(0, q - radius)
    c1 = min(shape_2d[1], q + radius + 1)
    local_mask[r0:r1, c0:c1] = 1
    return local_mask


def build_local_mask_3d(shape_3d, z, y, x, radius):
    local_mask = np.zeros(shape_3d, dtype=np.uint8)
    z0 = max(0, z - radius)
    z1 = min(shape_3d[0], z + radius + 1)
    y0 = max(0, y - radius)
    y1 = min(shape_3d[1], y + radius + 1)
    x0 = max(0, x - radius)
    x1 = min(shape_3d[2], x + radius + 1)
    local_mask[z0:z1, y0:y1, x0:x1] = 1
    return local_mask


def build_extractor(force2d=False, additional_settings=None):
    _check_dependencies()
    settings = {} if additional_settings is None else dict(additional_settings)
    if force2d:
        settings.setdefault("force2D", True)
        settings.setdefault("force2Ddimension", 0)

    extractor = featureextractor.RadiomicsFeatureExtractor(**settings)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.enableAllFeatures()
    return extractor


def _collect_grouped_features(result_dict, groups):
    grouped = {g: [] for g in groups}
    for key, val in result_dict.items():
        if str(key).startswith("diagnostics_"):
            continue
        for group_name in groups:
            prefix = FEATURE_GROUP_PREFIXES[group_name]
            if str(key).startswith(prefix):
                grouped[group_name].append(float(val))
                break
    return grouped


def _sanitize_and_scale(feature_matrix):
    feature_matrix = np.asarray(feature_matrix, dtype=np.float32)
    if feature_matrix.ndim != 2:
        raise ValueError("feature_matrix must be 2D.")
    feature_matrix[~np.isfinite(feature_matrix)] = np.nan
    if np.all(np.isnan(feature_matrix)):
        raise ValueError("All extracted feature values are NaN.")
    feature_matrix = SimpleImputer(strategy="median").fit_transform(feature_matrix)
    feature_matrix = MinMaxScaler().fit_transform(feature_matrix)
    return feature_matrix.astype(np.float32)


def _single_patch_features_2d(sub_img, p, q, radius, groups, extractor, spacing_xyz):
    local_mask = build_local_mask_2d(sub_img.shape, p, q, radius)
    img_ex = sitk.GetImageFromArray(sub_img[np.newaxis, ...].astype(np.float32))
    mask_ex = sitk.GetImageFromArray(local_mask[np.newaxis, ...].astype(np.uint8))
    img_ex.SetSpacing(tuple(float(v) for v in spacing_xyz))
    mask_ex.SetSpacing(tuple(float(v) for v in spacing_xyz))
    result = extractor.execute(img_ex, mask_ex)
    return _collect_grouped_features(result, groups)


def _single_patch_features_3d(sub_img, z, y, x, radius, groups, extractor, spacing_xyz):
    local_mask = build_local_mask_3d(sub_img.shape, z, y, x, radius)
    img_ex = sitk.GetImageFromArray(sub_img.astype(np.float32))
    mask_ex = sitk.GetImageFromArray(local_mask.astype(np.uint8))
    img_ex.SetSpacing(tuple(float(v) for v in spacing_xyz))
    mask_ex.SetSpacing(tuple(float(v) for v in spacing_xyz))
    result = extractor.execute(img_ex, mask_ex)
    return _collect_grouped_features(result, groups)


def extract_radiomic_features_2d(
    sub_img,
    sub_mask,
    radius=2,
    groups=DEFAULT_GROUPS_2D,
    pyradiomics_settings=None,
    spacing_xyz=(1.0, 1.0, 1.0),
    verbose=False,
):
    extractor = build_extractor(force2d=True, additional_settings=pyradiomics_settings)
    coords = np.argwhere(sub_mask > 0)
    if coords.size == 0:
        raise ValueError("sub_mask is empty.")

    collected = {g: [] for g in groups}
    total = len(coords)
    for idx, (p, q) in enumerate(coords, start=1):
        patch_feats = _single_patch_features_2d(
            sub_img, int(p), int(q), radius, groups, extractor, spacing_xyz=spacing_xyz
        )
        for g in groups:
            collected[g].append(patch_feats[g])
        if verbose and idx % 500 == 0:
            print(f"[TLCRH-2D] local radiomics: {idx}/{total}")

    return {g: _sanitize_and_scale(np.asarray(collected[g], dtype=np.float32)) for g in groups}


def extract_radiomic_features_3d(
    sub_img,
    sub_mask,
    radius=2,
    groups=DEFAULT_GROUPS_3D,
    pyradiomics_settings=None,
    spacing_xyz=(1.0, 1.0, 1.0),
    verbose=False,
):
    extractor = build_extractor(force2d=False, additional_settings=pyradiomics_settings)
    coords = np.argwhere(sub_mask > 0)
    if coords.size == 0:
        raise ValueError("sub_mask is empty.")

    collected = {g: [] for g in groups}
    total = len(coords)
    for idx, (z, y, x) in enumerate(coords, start=1):
        patch_feats = _single_patch_features_3d(
            sub_img, int(z), int(y), int(x), radius, groups, extractor, spacing_xyz=spacing_xyz
        )
        for g in groups:
            collected[g].append(patch_feats[g])
        if verbose and idx % 500 == 0:
            print(f"[TSH-3D] local radiomics: {idx}/{total}")

    return {g: _sanitize_and_scale(np.asarray(collected[g], dtype=np.float32)) for g in groups}


def stack_feature_groups(features, groups=None):
    if groups is None:
        groups = list(features.keys())
    mats = [features[g] for g in groups]
    return _sanitize_and_scale(np.hstack(mats))


def habitat_clustering(mask, features, n_clusters=6, random_state=42):
    if isinstance(features, dict):
        feature_matrix = stack_feature_groups(features)
    else:
        feature_matrix = _sanitize_and_scale(features)

    coords = np.argwhere(mask > 0)
    if feature_matrix.shape[0] != len(coords):
        raise ValueError(
            f"Number of feature rows ({feature_matrix.shape[0]}) does not match "
            f"number of tumor pixels/voxels ({len(coords)})."
        )

    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=20)
    labels = km.fit_predict(feature_matrix) + 1

    label_map = np.zeros_like(mask, dtype=np.int16)
    label_map[tuple(coords.T)] = labels.astype(np.int16)
    return label_map


def calculate_connectivity_metric(label_map, min_total_size=200, small_region_thresh=1):
    if label_map.ndim not in (2, 3):
        raise ValueError("label_map must be 2D or 3D.")

    total_size = int(np.sum(label_map > 0))
    if total_size == 0:
        return np.nan

    structure = ndimage.generate_binary_structure(label_map.ndim, label_map.ndim)
    sum_term = 0.0

    for l in np.unique(label_map):
        if l == 0:
            continue
        labeled_array, _ = ndimage.label(label_map == l, structure=structure)

        valid_count = 0
        max_size = 0
        for rid in np.unique(labeled_array):
            if rid == 0:
                continue
            region_size = int(np.sum(labeled_array == rid))
            if total_size <= min_total_size:
                if region_size <= small_region_thresh:
                    continue
            else:
                if region_size <= 1:
                    continue
            valid_count += 1
            if region_size > max_size:
                max_size = region_size

        if valid_count > 0:
            sum_term += max_size / valid_count

    return float(1.0 - sum_term / total_size)


def compute_tlcrh_tsh_same_cluster(
    image3d,
    mask3d,
    n_clusters=6,
    random_state=42,
    use_zscore_before_cluster=False,
    radius2d=2,
    radius3d=2,
    pyradiomics_settings=None,
    spacing_xyz=(1.0, 1.0, 1.0),
    verbose=False,
    min_total_size_2d=200,
    min_total_size_3d=500,
    small_region_thresh=1,
):
    image3d = np.asarray(image3d, dtype=np.float32)
    mask3d = np.asarray(mask3d).astype(bool)

    if image3d.shape != mask3d.shape:
        raise ValueError("image3d and mask3d must have the same shape.")
    if image3d.ndim != 3:
        raise ValueError("compute_tlcrh_tsh_same_cluster expects 3D image/mask.")
    if np.sum(mask3d) <= 0:
        return np.nan, np.nan, None
    if np.sum(mask3d) < n_clusters * 2:
        return np.nan, np.nan, None

    if use_zscore_before_cluster:
        image3d = zscore_normalize_within_mask(image3d, mask3d)

    img2d, mask2d, max_slice_idx = get_largest_slice(image3d, mask3d)
    sub_img2d, sub_mask2d, crop2d = locate_roi(img2d, mask2d, padding=radius2d)
    features2d = extract_radiomic_features_2d(
        sub_img=sub_img2d,
        sub_mask=sub_mask2d,
        radius=radius2d,
        groups=DEFAULT_GROUPS_2D,
        pyradiomics_settings=pyradiomics_settings,
        spacing_xyz=spacing_xyz,
        verbose=verbose,
    )
    cluster_map_2d = habitat_clustering(
        mask=sub_mask2d,
        features=features2d,
        n_clusters=n_clusters,
        random_state=random_state,
    )
    tlcrh = calculate_connectivity_metric(
        cluster_map_2d,
        min_total_size=min_total_size_2d,
        small_region_thresh=small_region_thresh,
    )

    sub_img3d, sub_mask3d, crop3d = locate_roi(image3d, mask3d, padding=radius3d)
    features3d = extract_radiomic_features_3d(
        sub_img=sub_img3d,
        sub_mask=sub_mask3d,
        radius=radius3d,
        groups=DEFAULT_GROUPS_3D,
        pyradiomics_settings=pyradiomics_settings,
        spacing_xyz=spacing_xyz,
        verbose=verbose,
    )
    cluster_map_3d = habitat_clustering(
        mask=sub_mask3d,
        features=features3d,
        n_clusters=n_clusters,
        random_state=random_state,
    )
    tsh = calculate_connectivity_metric(
        cluster_map_3d,
        min_total_size=min_total_size_3d,
        small_region_thresh=small_region_thresh,
    )

    extra = {
        "max_slice_idx": max_slice_idx,
        "tlcrh_cluster_map_2d": cluster_map_2d,
        "tsh_cluster_map_3d": cluster_map_3d,
        "tlcrh_crop_2d": crop2d,
        "tsh_crop_3d": crop3d,
        "spacing_xyz": tuple(float(v) for v in spacing_xyz),
    }
    return tlcrh, tsh, extra


compute_tlcrh_tsh_ithstyle = compute_tlcrh_tsh_same_cluster
