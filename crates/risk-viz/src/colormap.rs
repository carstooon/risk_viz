//! Colormaps for 3D risk and volatility surfaces:
//! - Zero-centered diverging palette (`cool blue < 0`, neutral at `0`, `warm red > 0`) for signed risk metrics.
//! - Perceptually ordered sequential palette (`deep indigo -> teal -> emerald -> gold`) for strictly positive volatility surfaces.

/// 5-stop diverging palette anchored cleanly at `0.0` (Coolwarm / trading-desk style).
const DIVERGING_STOPS: [(f32, [f32; 3]); 5] = [
    (-1.0, [0.08, 0.24, 0.64]), // deep cobalt blue
    (-0.5, [0.22, 0.56, 0.86]), // crisp sky blue
    (0.0, [0.86, 0.88, 0.92]),  // neutral zero ridge
    (0.5, [0.95, 0.55, 0.20]),  // warm amber
    (1.0, [0.76, 0.14, 0.18]),  // deep crimson
];

/// 5-stop sequential palette for strictly positive volatility surfaces (`t in [0.0, 1.0]`).
const SEQUENTIAL_STOPS: [(f32, [f32; 3]); 5] = [
    (0.00, [0.11, 0.14, 0.36]), // deep midnight indigo
    (0.25, [0.12, 0.42, 0.58]), // steel teal
    (0.50, [0.16, 0.67, 0.55]), // crisp emerald
    (0.75, [0.78, 0.82, 0.28]), // warm chartreuse
    (1.00, [0.98, 0.72, 0.18]), // bright gold
];

#[inline]
fn sample_stops(stops: &[(f32, [f32; 3])], t: f32, fallback: [f32; 3]) -> [f32; 3] {
    if !t.is_finite() {
        return fallback;
    }
    let clamped = t.clamp(stops[0].0, stops[stops.len() - 1].0);
    for pair in stops.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if clamped <= t1 {
            let alpha = ((clamped - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [
                c0[0] + alpha * (c1[0] - c0[0]),
                c0[1] + alpha * (c1[1] - c0[1]),
                c0[2] + alpha * (c1[2] - c0[2]),
            ];
        }
    }
    stops[stops.len() - 1].1
}

/// Maps a signed normalized value `t in [-1.0, 1.0]` to an RGB triple in `[0.0, 1.0]`.
///
/// Non-finite inputs safely map to the neutral `0.0` color.
#[inline]
pub fn diverging_rgb(t: f32) -> [f32; 3] {
    sample_stops(&DIVERGING_STOPS, t, DIVERGING_STOPS[2].1)
}

/// Maps a normalized positive value `t in [0.0, 1.0]` to an RGB triple in `[0.0, 1.0]`.
///
/// Non-finite inputs safely map to the midpoint color.
#[inline]
pub fn sequential_rgb(t: f32) -> [f32; 3] {
    sample_stops(&SEQUENTIAL_STOPS, t, SEQUENTIAL_STOPS[2].1)
}

/// Converts a `[f32; 3]` RGB color in `[0, 1]` to an `egui::Color32` for UI legend bars.
#[allow(clippy::cast_sign_loss)]
pub fn to_color32(rgb: [f32; 3]) -> eframe::egui::Color32 {
    eframe::egui::Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0).round() as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0).round() as u8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diverging_colormap_anchors_zero_and_separates_signs() {
        let neg = diverging_rgb(-1.0);
        let zero = diverging_rgb(0.0);
        let pos = diverging_rgb(1.0);

        // Negative is blue-dominant, positive is red-dominant, zero is near-neutral
        assert!(neg[2] > neg[0] + 0.3);
        assert!(pos[0] > pos[2] + 0.3);
        assert!((zero[0] - zero[2]).abs() < 0.1);
        assert_eq!(diverging_rgb(f32::NAN), zero);

        // Sequential colormap increases luminance monotonically from low to high.
        let low = sequential_rgb(0.0);
        let high = sequential_rgb(1.0);
        assert!(high[0] + high[1] > low[0] + low[1] + 1.0);
        assert_eq!(sequential_rgb(f32::NAN), sequential_rgb(0.5));
    }
}
