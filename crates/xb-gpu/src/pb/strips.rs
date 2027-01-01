//! Triangle-primitive conversion to strips and degenerate-triangle strip
//! sewing.
//!
//! Converts triangle lists, quads, fans, and polygons into `STRIP_SEP`-separated
//! triangle strips so consecutive indexed draws of mixed triangle primitives
//! can merge into a single indexed draw call. When the host Vulkan driver lacks
//! dynamic primitive restart (`extendedDynamicState2`), [`strips_sew`] stitches
//! separated strips together with zero-area degenerate bridge triangles while
//! preserving winding parity.

/// Separator written between joined strips in an uncompressed `u32` index
/// buffer (mapped to `0xFFFF` primitive restart or sewn with degenerate
/// bridges).
pub const STRIP_SEP: u32 = u32::MAX;

/// Returns `true` for NV2A `SET_BEGIN_END` primitives composed of triangles:
/// triangle list (`5`), triangle strip (`6`), triangle fan (`7`), quads (`8`),
/// quad strip (`9`), and polygon (`10`).
#[inline]
#[must_use]
pub const fn is_strip_kind(prim: u32) -> bool {
    prim >= 5 && prim <= 10
}

/// Returns the maximum number of `u32` index entries that `n` indices of
/// primitive `prim` expand to when converted to separated strips (`0` when the
/// primitive produces no triangles).
#[inline]
#[must_use]
pub const fn strips_room(prim: u32, n: usize) -> usize {
    match prim {
        5 if n >= 3 => 4 * (n / 3) + 1,
        6 | 9 if n >= 3 => n,
        7 | 10 if n >= 3 => 4 * (n - 2) + 1,
        8 if n >= 4 => 8 * (n / 4) + 1,
        _ => 0,
    }
}

/// Converts `n` indices of `prim` in place inside `v` (which must have length
/// at least `strips_room(prim, n)`) into `STRIP_SEP`-separated 3-vertex
/// triangle strips, returning the resulting entry count.
///
/// The final element always remains the draw's original last vertex so
/// post-draw current-attribute latching sees the exact same trailing vertex.
/// Triangle strips (`6`) and quad strips (`9`) are already in strip order and
/// are left unchanged.
pub fn strips_make(prim: u32, v: &mut [u32], n: usize) -> usize {
    if n == 0 {
        return 0;
    }
    let last = v[n - 1];
    let t = match prim {
        5 => {
            let t = n / 3;
            for i in (0..t).rev() {
                let (a, b, c) = (v[3 * i], v[3 * i + 1], v[3 * i + 2]);
                let w = 4 * i;
                v[w] = a;
                v[w + 1] = b;
                v[w + 2] = c;
                v[w + 3] = STRIP_SEP;
            }
            t
        }
        8 => {
            let qn = n / 4;
            for q in (0..qn).rev() {
                let (a, b, c, d) = (v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3]);
                let w = 8 * q;
                v[w] = a;
                v[w + 1] = b;
                v[w + 2] = c;
                v[w + 3] = STRIP_SEP;
                v[w + 4] = a;
                v[w + 5] = c;
                v[w + 6] = d;
                v[w + 7] = STRIP_SEP;
            }
            qn * 2
        }
        7 | 10 => {
            let hub = v[0];
            let t = n - 2;
            for i in (0..t).rev() {
                let (a, b) = (v[i + 1], v[i + 2]);
                let w = 4 * i;
                v[w] = a;
                v[w + 1] = b;
                v[w + 2] = hub;
                v[w + 3] = STRIP_SEP;
            }
            t
        }
        _ => return n,
    };
    if t == 0 {
        return 0;
    }
    if v[4 * t - 2] == last {
        4 * t - 1
    } else {
        // One-vertex trailing strip draws nothing while preserving `last`.
        v[4 * t] = last;
        4 * t + 1
    }
}

/// Returns the number of degenerate bridge indices (`2` or `3`) inserted after
/// `n` indices so the next sewn triangle strip begins at an even position and
/// preserves triangle winding and provoking vertices.
#[inline]
#[must_use]
pub const fn strips_gap(n: usize) -> usize {
    2 + (n & 1)
}

/// Sews `STRIP_SEP`-separated `u32` strip indices `v` into a single continuous
/// `u16` triangle strip in `out`, rebasing each vertex by `lo`.
///
/// `out` must have room for at most `v.len() + 2 * sep_count` indices. Returns
/// the number of `u16` indices written.
pub fn strips_sew(v: &[u32], lo: u32, out: &mut [u16]) -> usize {
    let mut k = 0usize;
    let mut last = 0u16;
    let mut begun = false;
    let mut apart = false;
    for &idx in v {
        if idx == STRIP_SEP {
            apart = begun;
            continue;
        }
        let x = (idx - lo) as u16;
        if apart {
            let gap = strips_gap(k);
            out[k] = last;
            for g in 1..gap {
                out[k + g] = x;
            }
            k += gap;
            apart = false;
        }
        out[k] = x;
        last = x;
        k += 1;
        begun = true;
    }
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_kind_and_room_match_nv2a_triangle_primitives() {
        assert!(!is_strip_kind(0));
        assert!(!is_strip_kind(4));
        for p in 5..=10 {
            assert!(is_strip_kind(p));
        }
        assert!(!is_strip_kind(11));

        assert_eq!(strips_room(5, 2), 0);
        assert_eq!(strips_room(5, 6), 9);
        assert_eq!(strips_room(6, 5), 5);
        assert_eq!(strips_room(7, 4), 9);
        assert_eq!(strips_room(8, 3), 0);
        assert_eq!(strips_room(8, 4), 9);
        assert_eq!(strips_room(9, 4), 4);
        assert_eq!(strips_room(10, 5), 13);
    }

    #[test]
    fn strips_make_converts_lists_quads_and_fans_preserving_last_vertex() {
        // Triangle list with exact multiple of 3: last vertex is already at end.
        let mut list = vec![10, 11, 12, 20, 21, 22, 0, 0, 0];
        let n = strips_make(5, &mut list, 6);
        assert_eq!(&list[..n], &[10, 11, 12, STRIP_SEP, 20, 21, 22]);

        // Triangle list with trailing unused vertex 99: preserved as a 1-vertex strip.
        let mut list_rem = vec![10, 11, 12, 99, 0];
        let n_rem = strips_make(5, &mut list_rem, 4);
        assert_eq!(&list_rem[..n_rem], &[10, 11, 12, STRIP_SEP, 99]);

        // Quad -> two separated triangles (a,b,c) and (a,c,d); last vertex d is at end.
        let mut quad = vec![1, 2, 3, 4, 0, 0, 0, 0, 0];
        let nq = strips_make(8, &mut quad, 4);
        assert_eq!(&quad[..nq], &[1, 2, 3, STRIP_SEP, 1, 3, 4]);

        // Fan (0, 1, 2, 3) -> (1, 2, 0), (2, 3, 0), plus trailing vertex 3.
        let mut fan = vec![0, 1, 2, 3, 0, 0, 0, 0, 0];
        let nf = strips_make(7, &mut fan, 4);
        assert_eq!(&fan[..nf], &[1, 2, 0, STRIP_SEP, 2, 3, 0, STRIP_SEP, 3]);

        // Triangle strip left untouched.
        let mut strip = vec![4, 5, 6, 7];
        assert_eq!(strips_make(6, &mut strip, 4), 4);
        assert_eq!(strip, vec![4, 5, 6, 7]);
    }

    #[test]
    fn strips_sew_inserts_parity_preserving_degenerate_bridges() {
        // First strip has odd length 3 -> gap is 3 (last, next, next), placing
        // second strip at index 6 (even).
        // Second strip has length 4 -> total 10 (even), gap to third is 2 (last, next),
        // placing third strip at index 12 (even).
        let input = [10, 11, 12, STRIP_SEP, 20, 21, 22, 23, STRIP_SEP, 30, 31, 32];
        let mut out = vec![0u16; 32];
        let written = strips_sew(&input, 10, &mut out);
        assert_eq!(
            &out[..written],
            &[
                0, 1, 2, // strip 0 (len 3, ends at 2)
                2, 10, 10, // gap 3 (even alignment at index 6)
                10, 11, 12, 13, // strip 1 (len 4, ends at 13)
                13, 20, // gap 2 (even alignment at index 12)
                20, 21, 22, // strip 2 (len 3)
            ]
        );
    }
}
