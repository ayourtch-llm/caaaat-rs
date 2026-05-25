//! Resolution × aspect-ratio bucket configuration tables, ported from
//! `longcat_video/utils/bukcet_config.py` (typo retained upstream).
//!
//! The demo scripts call `get_bucket_config(resolution, scale_factor_spatial)`
//! to pick the (height, width) that the pipeline should generate for a
//! given source aspect ratio. The Python tables are dicts keyed by
//! string-formatted ratios ('0.50', '1.00', etc.); we lift them into
//! sorted `(ratio: f64, (h, w))` slices so a binary-search "nearest"
//! lookup is straightforward.
//!
//! For `[480p, 720p] × [16/32, 64, 128, 256]` there are 8 buckets; each
//! is a `&'static [(f64, (u32, u32))]` ordered by ratio ascending.

use std::cmp::Ordering;

/// Source resolution (480p ≈ 627px short side, 720p ≈ 960px short side).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resolution {
    P480,
    P720,
}

/// Single bucket: aspect ratio (W / H) → target (height, width).
pub type BucketEntry = (f64, (u32, u32));

// 480p ===============================================================

/// `ASPECT_RATIO_627` — for `scale_factor_spatial ∈ {16, 32}`.
pub const ASPECT_RATIO_627: &[BucketEntry] = &[
    (0.26, (320, 1216)),
    (0.31, (352, 1120)),
    (0.38, (384, 1024)),
    (0.43, (416, 960)),
    (0.52, (448, 864)),
    (0.58, (480, 832)),
    (0.67, (512, 768)),
    (0.74, (544, 736)),
    (0.86, (576, 672)),
    (0.95, (608, 640)),
    (1.05, (640, 608)),
    (1.17, (672, 576)),
    (1.29, (704, 544)),
    (1.35, (736, 544)),
    (1.50, (768, 512)),
    (1.67, (800, 480)),
    (1.73, (832, 480)),
    (2.00, (896, 448)),
    (2.31, (960, 416)),
    (2.58, (992, 384)),
    (2.75, (1056, 384)),
    (3.09, (1088, 352)),
    (3.70, (1184, 320)),
    (3.80, (1216, 320)),
    (3.90, (1248, 320)),
    (4.00, (1280, 320)),
];

/// `ASPECT_RATIO_627_F64` — for `scale_factor_spatial = 64`.
pub const ASPECT_RATIO_627_F64: &[BucketEntry] = &[
    (0.26, (320, 1216)),
    (0.38, (384, 1024)),
    (0.50, (448, 896)),
    (0.67, (512, 768)),
    (0.82, (576, 704)),
    (1.00, (640, 640)),
    (1.22, (704, 576)),
    (1.50, (768, 512)),
    (1.86, (832, 448)),
    (2.00, (896, 448)),
    (2.50, (960, 384)),
    (2.83, (1088, 384)),
    (3.60, (1152, 320)),
    (3.80, (1216, 320)),
    (4.00, (1280, 320)),
];

/// `ASPECT_RATIO_627_F128` — for `scale_factor_spatial = 128`.
pub const ASPECT_RATIO_627_F128: &[BucketEntry] = &[
    (0.25, (256, 1024)),
    (0.38, (384, 1024)),
    (0.43, (384, 896)),
    (0.57, (512, 896)),
    (0.67, (512, 768)),
    (1.00, (640, 640)),
    (1.50, (768, 512)),
    (1.75, (896, 512)),
    (2.33, (896, 384)),
    (2.67, (1024, 384)),
    (4.00, (1024, 256)),
];

/// `ASPECT_RATIO_627_F256` — for `scale_factor_spatial = 256`.
pub const ASPECT_RATIO_627_F256: &[BucketEntry] = &[
    (0.25, (256, 1024)),
    (0.33, (256, 768)),
    (0.50, (256, 512)),
    (0.67, (512, 768)),
    (1.00, (512, 512)),
    (1.50, (768, 512)),
    (2.00, (512, 256)),
    (3.00, (768, 256)),
    (4.00, (1024, 256)),
];

// 720p ===============================================================

/// `ASPECT_RATIO_960` — for `scale_factor_spatial ∈ {16, 32}`.
pub const ASPECT_RATIO_960: &[BucketEntry] = &[
    (0.25, (480, 1920)),
    (0.29, (512, 1792)),
    (0.32, (544, 1696)),
    (0.36, (576, 1600)),
    (0.40, (608, 1504)),
    (0.49, (672, 1376)),
    (0.54, (704, 1312)),
    (0.59, (736, 1248)),
    (0.69, (800, 1152)),
    (0.74, (832, 1120)),
    (0.82, (864, 1056)),
    (0.88, (896, 1024)),
    (0.94, (928, 992)),
    (1.00, (960, 960)),
    (1.07, (992, 928)),
    (1.14, (1024, 896)),
    (1.22, (1056, 864)),
    (1.31, (1088, 832)),
    (1.35, (1120, 832)),
    (1.44, (1152, 800)),
    (1.70, (1248, 736)),
    (2.00, (1344, 672)),
    (2.05, (1376, 672)),
    (2.47, (1504, 608)),
    (2.53, (1536, 608)),
    (2.83, (1632, 576)),
    (3.06, (1664, 544)),
    (3.12, (1696, 544)),
    (3.62, (1856, 512)),
    (3.93, (1888, 480)),
    (4.00, (1920, 480)),
];

/// `ASPECT_RATIO_960_F64`.
pub const ASPECT_RATIO_960_F64: &[BucketEntry] = &[
    (0.22, (448, 2048)),
    (0.29, (512, 1792)),
    (0.36, (576, 1600)),
    (0.45, (640, 1408)),
    (0.55, (704, 1280)),
    (0.63, (768, 1216)),
    (0.76, (832, 1088)),
    (0.88, (896, 1024)),
    (1.00, (960, 960)),
    (1.14, (1024, 896)),
    (1.31, (1088, 832)),
    (1.50, (1152, 768)),
    (1.58, (1216, 768)),
    (1.82, (1280, 704)),
    (1.91, (1344, 704)),
    (2.20, (1408, 640)),
    (2.30, (1472, 640)),
    (2.67, (1536, 576)),
    (2.89, (1664, 576)),
    (3.62, (1856, 512)),
    (3.75, (1920, 512)),
];

/// `ASPECT_RATIO_960_F128`.
pub const ASPECT_RATIO_960_F128: &[BucketEntry] = &[
    (0.20, (384, 1920)),
    (0.27, (512, 1920)),
    (0.33, (512, 1536)),
    (0.42, (640, 1536)),
    (0.50, (640, 1280)),
    (0.60, (768, 1280)),
    (0.67, (768, 1152)),
    (0.78, (896, 1152)),
    (1.00, (1024, 1024)),
    (1.29, (1152, 896)),
    (1.50, (1152, 768)),
    (1.67, (1280, 768)),
    (2.00, (1280, 640)),
    (2.40, (1536, 640)),
    (3.00, (1536, 512)),
    (3.75, (1920, 512)),
    (5.00, (1920, 384)),
];

/// `ASPECT_RATIO_960_F256`.
pub const ASPECT_RATIO_960_F256: &[BucketEntry] = &[
    (0.33, (512, 1536)),
    (0.60, (768, 1280)),
    (1.00, (1024, 1024)),
    (1.67, (1280, 768)),
    (3.00, (1536, 512)),
];

/// Mirrors `get_bucket_config(resolution, scale_factor_spatial)`. Returns
/// the lookup table for the requested combination; the supported
/// `scale_factor_spatial` values are 16, 32, 64, 128, 256 (16 and 32
/// share the same table). Unsupported combos return `None` — Python
/// raises `ValueError` here.
pub fn get_bucket_config(
    resolution: Resolution,
    scale_factor_spatial: u32,
) -> Option<&'static [BucketEntry]> {
    use Resolution::*;
    match (resolution, scale_factor_spatial) {
        (P480, 16 | 32) => Some(ASPECT_RATIO_627),
        (P480, 64) => Some(ASPECT_RATIO_627_F64),
        (P480, 128) => Some(ASPECT_RATIO_627_F128),
        (P480, 256) => Some(ASPECT_RATIO_627_F256),
        (P720, 16 | 32) => Some(ASPECT_RATIO_960),
        (P720, 64) => Some(ASPECT_RATIO_960_F64),
        (P720, 128) => Some(ASPECT_RATIO_960_F128),
        (P720, 256) => Some(ASPECT_RATIO_960_F256),
        _ => None,
    }
}

/// Pick the bucket entry whose aspect ratio is closest to `aspect`.
/// The bucket arrays are sorted ascending by ratio, so this is a
/// linear scan with early break (small N ≤ 31).
pub fn pick_bucket(bucket: &[BucketEntry], aspect: f64) -> (u32, u32) {
    assert!(!bucket.is_empty(), "bucket must be non-empty");
    let mut best = &bucket[0];
    let mut best_diff = (best.0 - aspect).abs();
    for entry in &bucket[1..] {
        let diff = (entry.0 - aspect).abs();
        match diff.partial_cmp(&best_diff) {
            Some(Ordering::Less) => {
                best = entry;
                best_diff = diff;
            }
            // Ties: keep the earlier one (Python dict iteration order
            // would too, since 3.7+).
            _ => {}
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_known_combos() {
        assert!(get_bucket_config(Resolution::P480, 16).is_some());
        assert!(get_bucket_config(Resolution::P480, 32).is_some());
        assert!(get_bucket_config(Resolution::P480, 64).is_some());
        assert!(get_bucket_config(Resolution::P480, 128).is_some());
        assert!(get_bucket_config(Resolution::P480, 256).is_some());
        assert!(get_bucket_config(Resolution::P720, 16).is_some());
        assert!(get_bucket_config(Resolution::P720, 256).is_some());
        assert!(get_bucket_config(Resolution::P480, 99).is_none());
    }

    #[test]
    fn p480_table_starts_at_16_aliased() {
        // Both 16 and 32 should return the same table.
        let a = get_bucket_config(Resolution::P480, 16).unwrap();
        let b = get_bucket_config(Resolution::P480, 32).unwrap();
        assert!(std::ptr::eq(a, b));
    }

    #[test]
    fn pick_bucket_picks_nearest() {
        let bucket = get_bucket_config(Resolution::P720, 256).unwrap();
        // Exact match.
        assert_eq!(pick_bucket(bucket, 1.00), (1024, 1024));
        // Closer to 0.60 than 1.00.
        assert_eq!(pick_bucket(bucket, 0.65), (768, 1280));
        // Way below first entry — picks first.
        assert_eq!(pick_bucket(bucket, 0.10), (512, 1536));
        // Way above last entry — picks last.
        assert_eq!(pick_bucket(bucket, 100.0), (1536, 512));
    }

    #[test]
    fn p480_default_table_includes_demo_size() {
        // The text-to-video demo hardcodes height=480, width=832 — that
        // pairs with aspect=480/832≈0.577, table entry at 0.58.
        let bucket = get_bucket_config(Resolution::P480, 16).unwrap();
        assert_eq!(pick_bucket(bucket, 480.0 / 832.0), (480, 832));
    }
}
