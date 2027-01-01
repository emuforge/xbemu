//! The lab's pictures: the title's frame put in a window of 640 by 480, as
//! the app's window showed it when the lab began, so that prints stay
//! comparable from one build to the next, and written as JPEG or BMP.

use std::path::Path;

/// The window's size.
pub const WINDOW: (u32, u32) = (640, 480);

/// The height from which a frame is high definition: it keeps its own
/// shape. A frame in standard definition fills a 4:3 window.
const HIGH_DEFINITION: u32 = 720;

/// Puts the title's frame (RGBA, rows from the top) in the window: a
/// standard-definition frame fills it, and a high-definition one keeps its
/// own shape, with black around it. Each dot of the window is the mean of
/// the frame's dots under it.
pub fn window(frame: &[u8], (width, height): (u32, u32), into: &mut Vec<u8>) {
    let (ww, wh) = WINDOW;
    into.clear();
    into.resize(ww as usize * wh as usize * 4, 0);
    for alpha in into.iter_mut().skip(3).step_by(4) {
        *alpha = 0xFF;
    }
    if width == 0 || height == 0 || frame.len() < width as usize * height as usize * 4 {
        return;
    }
    let (pw, ph) = if height < HIGH_DEFINITION {
        (ww, wh)
    } else if u64::from(width) * u64::from(wh) >= u64::from(height) * u64::from(ww) {
        (ww, ((u64::from(height) * u64::from(ww) / u64::from(width)) as u32).max(1))
    } else {
        (((u64::from(width) * u64::from(wh) / u64::from(height)) as u32).max(1), wh)
    };
    let placed = shrink(frame, (width, height), (pw, ph));
    let (x0, y0) = ((ww - pw) / 2, (wh - ph) / 2);
    for row in 0..ph {
        let to = ((y0 + row) * ww + x0) as usize * 4;
        let from = (row * pw) as usize * 4;
        into[to..to + pw as usize * 4].copy_from_slice(&placed[from..from + pw as usize * 4]);
    }
}

/// A picture of another size: each dot is the mean of the dots under it, or
/// the one dot under it where it grows.
pub fn shrink(rgba: &[u8], (w, h): (u32, u32), (tw, th): (u32, u32)) -> Vec<u8> {
    let mut out = Vec::with_capacity(tw as usize * th as usize * 4);
    for ty in 0..th {
        let y0 = u64::from(ty) * u64::from(h) / u64::from(th);
        let y1 = (u64::from(ty + 1) * u64::from(h) / u64::from(th)).max(y0 + 1);
        for tx in 0..tw {
            let x0 = u64::from(tx) * u64::from(w) / u64::from(tw);
            let x1 = (u64::from(tx + 1) * u64::from(w) / u64::from(tw)).max(x0 + 1);
            let mut sum = [0u64; 3];
            for y in y0..y1 {
                let row = y as usize * w as usize * 4;
                for x in x0..x1 {
                    let p = &rgba[row + x as usize * 4..][..3];
                    for (s, &c) in sum.iter_mut().zip(p) {
                        *s += u64::from(c);
                    }
                }
            }
            let n = (y1 - y0) * (x1 - x0);
            out.extend(sum.map(|s| (s / n) as u8));
            out.push(0xFF);
        }
    }
    out
}

/// Writes a picture of the window's size: a JPEG when the name ends in
/// `.jpg`, else a 32-bit BMP.
///
/// # Errors
/// It cannot be encoded or written.
pub fn write(path: &Path, rgba: &[u8]) -> Result<(), String> {
    let (w, h) = WINDOW;
    let jpeg = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("jpg"));
    if jpeg {
        let mut encoder = jpeg_encoder::Encoder::new_file(path, 80).map_err(|e| e.to_string())?;
        encoder.set_sampling_factor(jpeg_encoder::SamplingFactor::R_4_4_4);
        return encoder
            .encode(rgba, w as u16, h as u16, jpeg_encoder::ColorType::Rgba)
            .map_err(|e| e.to_string());
    }
    let mut bmp = Vec::with_capacity(54 + rgba.len());
    bmp.extend(b"BM");
    bmp.extend((54 + rgba.len() as u32).to_le_bytes());
    bmp.extend([0; 4]);
    bmp.extend(54u32.to_le_bytes());
    bmp.extend(40u32.to_le_bytes());
    bmp.extend(w.to_le_bytes());
    // Top-down
    bmp.extend((-(h as i32)).to_le_bytes());
    bmp.extend(1u16.to_le_bytes());
    bmp.extend(32u16.to_le_bytes());
    bmp.extend([0; 24]);
    for p in rgba.as_chunks::<4>().0 {
        bmp.extend([p[2], p[1], p[0], p[3]]);
    }
    std::fs::write(path, bmp).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_standard_frame_fills_the_window_and_a_wide_one_keeps_its_shape() {
        let white = vec![0xFF; 1280 * 720 * 4];
        let mut window = Vec::new();
        super::window(&white, (1280, 720), &mut window);
        // 640 by 360 in the middle, black above and below
        let at = |x: usize, y: usize| window[(y * 640 + x) * 4];
        assert_eq!((at(0, 0), at(0, 59), at(0, 60), at(639, 419), at(0, 420)), (0, 0, 255, 255, 0));
        let sd = vec![0x80; 720 * 480 * 4];
        super::window(&sd, (720, 480), &mut window);
        assert!(window.chunks(4).all(|p| p == [0x80, 0x80, 0x80, 0xFF]));
    }

    #[test]
    fn a_dot_is_the_mean_of_those_under_it() {
        let two = [0, 0, 0, 255, 200, 100, 50, 255];
        assert_eq!(shrink(&two, (2, 1), (1, 1)), [100, 50, 25, 255]);
        assert_eq!(shrink(&two[..4], (1, 1), (2, 1)), [0, 0, 0, 255, 0, 0, 0, 255]);
    }
}
