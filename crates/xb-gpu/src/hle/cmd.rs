//! Front-end to back-end HLE GPU command types and state diffing.
//!
//! Defines the typed command stream passed from the push-buffer decoder to the
//! Vulkan render thread, along with compact 64-byte-chunk draw-state diffing so
//! hot-path state changes require no heap allocation.

/// Special `map[0]` value in [`HleCmdZRead`] indicating 16-bit half-word reads
/// (destination is twice the source's width in 16-bit luminance texels).
pub const HLE_ZREAD_HALVES: u8 = 5;

/// Number of D3D visibility test indices supported by the report table.
pub const HLE_VIS_INDICES: u32 = 16_384;

/// Sentinel index for a visibility test identified only by its guest report PA.
pub const HLE_VIS_NO_INDEX: u32 = 0xFFFF_FFFF;

/// Timestamp written for a completed visibility test report.
pub const HLE_VIS_TIMESTAMP: u64 = 0x0011_2233_4455_6677;

/// Maximum number of pre-created surfaces carried in [`HleCmdDevice`].
pub const HLE_CMD_MAX_SURF: usize = 6;

/// Maximum number of rectangles carried in clear, copy, and upload commands.
pub const HLE_CMD_MAX_RECTS: usize = 8;

/// Maximum number of exclusive window clip rectangles in [`HleCmdViewport`].
pub const HLE_XCLIP_MAX: usize = 8;

/// Beta weight mask in [`HleCmdCopy::mix`] for 2D `BLEND_AND` blits (`0..=255`).
pub const HLE_MIX_BETA: u32 = 0xFF;

/// Flag in [`HleCmdCopy::mix`] multiplying beta by source pixel alpha.
pub const HLE_MIX_ALPHA: u32 = 0x100;

/// `resolve` value in [`HleCmdCopy`] selecting a whole-surface raw byte copy
/// between format-twinned linear surfaces at guest resolution.
pub const HLE_COPY_BYTES: u32 = 2;

/// `dump_off` sentinel in [`HleCmdSwap`] meaning no observation dump.
pub const HLE_SWAP_NO_DUMP: u32 = 0xFFFF_FFFF;

/// `arena_off` sentinel in [`HleCmdReadback`] for direct linear readback.
pub const HLE_RB_DIRECT: u32 = 0xFFFF_FFFF;

/// `arena_off` sentinel in [`HleCmdReadback`] for tightly packed readback into
/// the landing buffer (swizzled into guest RAM on completion).
pub const HLE_RB_PACKED: u32 = 0xFFFF_FFFE;

/// Number of canonical render-state words in [`HleCmdState`].
pub const HLE_RS_COUNT: usize = 166;

/// Number of NV2A texture stages.
pub const HLE_TSS_STAGES: usize = 4;

/// Number of texture-stage-state words per stage.
pub const HLE_TSS_COUNT: usize = 32;

/// Maximum vertex buffer bindings in [`HleCmdDraw`].
pub const HLE_DRAW_MAX_BIND: usize = 16;

/// Number of NV2A vertex attributes in [`HleCmdDraw`].
pub const HLE_DRAW_ATTRS: usize = 16;

/// Bit in [`HleCmdDraw::guest_vb`] indicating the FVF stream is read in place
/// from guest RAM.
pub const HLE_DRAW_GUEST_FVF: u32 = 1u32 << 31;

/// Sentinel in [`HleCmdDraw::ff_ubo`] meaning no fixed-function uniform block.
pub const HLE_DRAW_NO_UBO: u32 = 0xFFFF_FFFF;

/// Bit in [`HleCmdDraw::ff_lights`] indicating the UBO carries material and
/// light data.
pub const HLE_DRAW_LIT_DATA: u32 = 1u32 << 31;

/// `tex_ord` code for `A8B8G8R8` (bytes R, G, B, A) over an `A8R8G8B8` target.
pub const HLE_DRAW_ORD_ABGR: u32 = 1;

/// `tex_ord` code for `B8G8R8A8` (bytes A, R, G, B) over an `A8R8G8B8` target.
pub const HLE_DRAW_ORD_BGRA: u32 = 2;

/// `tex_ord` code for `R8G8B8A8` (bytes A, B, G, R) over an `A8R8G8B8` target.
pub const HLE_DRAW_ORD_RGBA: u32 = 3;

/// `tex_ord` code for `A8` (`(1, 1, 1, byte)`) over an 8-bit target.
pub const HLE_DRAW_ORD_A8: u32 = 1;

/// `tex_ord` code for `AL8` (byte replicated to all four channels) over an
/// 8-bit target.
pub const HLE_DRAW_ORD_AL8: u32 = 2;

/// Bit in [`HleCmdDraw::tex_ord`] indicating stage `s` has no alpha channel
/// over an `A8R8G8B8` target (sampled alpha reads as `1.0`).
#[inline]
#[must_use]
pub const fn hle_draw_ord_xa(stage: usize) -> u32 {
    1u32 << (8 + stage)
}

/// Bit in [`HleCmdDraw::taps`] indicating stage `s` is a quad's sole tap of a
/// colour target.
#[inline]
#[must_use]
pub const fn hle_draw_tap1(stage: usize) -> u32 {
    16u32 << stage
}

/// Bit in [`HleCmdDraw::taps`] indicating stage `s` reads a colour target with
/// the NV2A Gaussian convolution filter.
#[inline]
#[must_use]
pub const fn hle_draw_soft(stage: usize) -> u32 {
    256u32 << stage
}

/// Total `u32` words in the serialized view of [`HleCmdState`].
pub const HLE_STATE_WORDS: usize = HLE_RS_COUNT + HLE_TSS_STAGES * HLE_TSS_COUNT + 16 + 7;

/// Chunk granularity in `u32` words (64 bytes) for draw-state diffing.
pub const HLE_STATE_CHUNK_WORDS: usize = 16;

/// Maximum `u32` words carried inline by a single [`HleCmdStatePart`] (256
/// bytes, avoiding heap allocation on the hot path).
pub const HLE_STATE_PART_MAX_WORDS: usize = 64;

/// Command opcode identifying each variant of [`HleCmd`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum HleOp {
    /// Ring wrap filler (never delivered to consumers).
    #[default]
    Pad = 0,
    /// Create the rendering device and its initial surfaces.
    DeviceCreate = 1,
    /// Reset the rendering device and replace its surfaces.
    DeviceReset = 2,
    /// Create a render-target-capable surface object.
    ObjCreate = 4,
    /// Schedule destruction of a surface object after a timeline value.
    ObjDestroy = 5,
    /// Bind colour and depth-stencil render targets.
    SetRt = 6,
    /// Set viewport and scissor clip rectangle.
    Viewport = 7,
    /// Clear bound render targets.
    Clear = 8,
    /// Present a frame (submit boundary).
    Swap = 9,
    /// Signal a timeline fence (submit boundary).
    Kick = 11,
    /// Read back a surface to guest RAM or the landing buffer.
    Readback = 12,
    /// Replace the full draw state.
    State = 13,
    /// Define a texture object from staged arena texels.
    Tex = 14,
    /// Issue a draw call.
    Draw = 15,
    /// Upload vertex shader microcode for a program hash.
    Vsh = 16,
    /// Begin a visibility (occlusion) test query.
    VisBegin = 17,
    /// End a visibility test query and write its result.
    VisEnd = 18,
    /// Apply a changed slice of [`HleCmdState`].
    StatePart = 19,
    /// Update the display gamma ramp.
    Gamma = 20,
    /// Update or disable the video overlay.
    Overlay = 21,
    /// Copy or resolve rectangles between two surfaces.
    Copy = 22,
    /// Reinterpret a depth-stencil surface as colour texels.
    ZRead = 23,
    /// Upload CPU-written linear rows into a surface image.
    Upload = 25,
    /// Reinterpret a colour surface's words into a depth-stencil surface.
    ZWrite = 26,
    /// Repeat the preceding draw with shifted vertex range.
    DrawMore = 27,
}

/// Axis-aligned integer rectangle `[x1, x2) x [y1, y2)`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HleRect {
    /// Left X coordinate.
    pub x1: i32,
    /// Top Y coordinate.
    pub y1: i32,
    /// Right X coordinate (exclusive).
    pub x2: i32,
    /// Bottom Y coordinate (exclusive).
    pub y2: i32,
}

/// Surface descriptor shared by device creation and object creation commands.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct HleSurfDesc {
    /// Front-end object identifier.
    pub id: u32,
    /// Xbox `X_D3DFORMAT` pixel format code.
    pub xfmt: u32,
    /// Surface width in pixels (multisample-scaled).
    pub w: u32,
    /// Surface height in pixels (multisample-scaled).
    pub h: u32,
    /// Guest physical address of the backing memory.
    pub pa: u32,
    /// Row pitch in bytes (`0` for swizzled layouts).
    pub pitch: u32,
    /// Surface role (`0` for application surfaces).
    pub role: u32,
    /// Owning parent texture object ID if this surface is a level/face view.
    pub parent: u32,
    /// Total mipmap levels (`0` means `1`).
    pub levels: u16,
    /// Total faces (`0` means `1`, `6` for cubemaps).
    pub faces: u16,
    /// Mipmap level index within `parent`.
    pub level: u16,
    /// Face index within `parent`.
    pub face: u16,
    /// When nonzero (`1`), kept at guest resolution regardless of render scale.
    pub native: u16,
}

/// Device creation or reset command payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdDevice {
    /// Display (front buffer) width in pixels.
    pub disp_w: u32,
    /// Display (front buffer) height in pixels.
    pub disp_h: u32,
    /// Object ID of the surface presented by swap.
    pub present_id: u32,
    /// Number of valid entries in [`Self::surf`].
    pub nsurf: u32,
    /// Initial render-target surfaces.
    pub surf: [HleSurfDesc; HLE_CMD_MAX_SURF],
}

/// Surface object creation payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdObj {
    /// Surface parameters.
    pub s: HleSurfDesc,
}

/// Deferred surface destruction payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdObjDestroy {
    /// Destroy once this timeline value has completed on the GPU.
    pub after: u64,
    /// Surface object ID to destroy.
    pub id: u32,
}

/// Render-target binding payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdSetRt {
    /// Colour render target object ID (`0` = none).
    pub rt: u32,
    /// Depth-stencil render target object ID (`0` = none).
    pub ds: u32,
}

/// Viewport and scissor clip state payload.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HleCmdViewport {
    /// Viewport X origin in render-target pixels.
    pub x: u32,
    /// Viewport Y origin in render-target pixels.
    pub y: u32,
    /// Viewport width in render-target pixels.
    pub w: u32,
    /// Viewport height in render-target pixels.
    pub h: u32,
    /// Minimum depth value.
    pub minz: f32,
    /// Maximum depth value.
    pub maxz: f32,
    /// Screen-space X offset added by fixed-function rendering.
    pub offx: f32,
    /// Screen-space Y offset added by fixed-function rendering.
    pub offy: f32,
    /// Nonzero to clip rendering to `(cx1, cy1, cx2, cy2)` instead of the
    /// viewport.
    pub clip: u32,
    /// Clip left X.
    pub cx1: i32,
    /// Clip top Y.
    pub cy1: i32,
    /// Clip right X.
    pub cx2: i32,
    /// Clip bottom Y.
    pub cy2: i32,
    /// Nonzero when rendering is clipped outside exclusive window clip rects.
    pub xclip: u32,
    /// Number of valid keep-rectangles in [`Self::xr`] (`0` with `xclip != 0`
    /// discards all pixels).
    pub xn: u32,
    /// Keep-rectangles `[x1, y1, x2, y2)` in render-target pixels outside the
    /// exclusive window clip regions.
    pub xr: [[i32; 4]; HLE_XCLIP_MAX],
}

/// Render-target clear payload.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HleCmdClear {
    /// `D3DCLEAR_*` mask bits.
    pub flags: u32,
    /// Clear colour in `0xAARRGGBB` (`D3DCOLOR`) format.
    pub color: u32,
    /// Clear depth value.
    pub z: f32,
    /// Clear stencil value.
    pub stencil: u32,
    /// Number of valid rectangles in [`Self::rect`] (`0` clears the whole
    /// target).
    pub nrects: u32,
    /// Clip rectangles for the clear.
    pub rect: [HleRect; HLE_CMD_MAX_RECTS],
}

/// Surface-to-surface copy or resolve payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdCopy {
    /// Source surface object ID.
    pub src: u32,
    /// Destination surface object ID.
    pub dst: u32,
    /// `0` = rectangle copy, `1` = whole-surface filtered resolve,
    /// [`HLE_COPY_BYTES`] = raw byte copy across format-twinned surfaces.
    pub resolve: u32,
    /// Destination mipmap level when `dst` owns multiple levels.
    pub dst_level: u32,
    /// `0` for plain copy, or [`HLE_MIX_BETA`] / [`HLE_MIX_ALPHA`] for 2D
    /// `BLEND_AND` colour blending into the destination.
    pub mix: u32,
    /// Number of valid rectangles in [`Self::rect`].
    pub nrects: u32,
    /// Source rectangles in pixels.
    pub rect: [HleRect; HLE_CMD_MAX_RECTS],
    /// Destination X origins per rectangle.
    pub x: [i32; HLE_CMD_MAX_RECTS],
    /// Destination Y origins per rectangle.
    pub y: [i32; HLE_CMD_MAX_RECTS],
}

/// CPU-written linear texel upload payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdUpload {
    /// Destination surface object ID.
    pub dst: u32,
    /// Guest physical address of the linear source surface.
    pub pa: u32,
    /// Source row pitch in bytes.
    pub pitch: u32,
    /// Starting guest physical address of the copied row span.
    pub lo: u32,
    /// `0` to read directly from guest RAM, or `arena_offset + 1`.
    pub arena: u32,
    /// Number of valid rectangles in [`Self::rect`].
    pub nrects: u32,
    /// Source rectangles in guest pixels.
    pub rect: [HleRect; HLE_CMD_MAX_RECTS],
    /// Destination X origins in guest pixels.
    pub x: [i32; HLE_CMD_MAX_RECTS],
    /// Destination Y origins in guest pixels.
    pub y: [i32; HLE_CMD_MAX_RECTS],
}

/// Frame presentation (swap) payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdSwap {
    /// Timeline value signalled when this frame finishes.
    pub value: u64,
    /// Monotonic swap counter.
    pub swap_id: u32,
    /// Surface object ID presented.
    pub surf: u32,
    /// Guest physical address of the presented surface (`0` if unknown).
    pub pa: u32,
    /// Arena offset for observation copy, or [`HLE_SWAP_NO_DUMP`].
    pub dump_off: u32,
    /// Shown width from top-left in guest pixels (`0` = full surface).
    pub src_w: u32,
    /// Shown height from top-left in guest pixels (`0` = full surface).
    pub src_h: u32,
}

/// Timeline fence / submission kick payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdFence {
    /// Timeline value to signal.
    pub value: u64,
}

/// Surface-to-memory readback payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdReadback {
    /// Timeline value signalled by this readback (`0` = no separate submit).
    pub value: u64,
    /// Source surface object ID.
    pub surf: u32,
    /// Destination guest physical address.
    pub pa: u32,
    /// Destination row pitch in bytes.
    pub pitch: u32,
    /// Arena offset, [`HLE_RB_DIRECT`], or [`HLE_RB_PACKED`].
    pub arena_off: u32,
    /// Source mipmap level.
    pub level: u32,
    /// Source cubemap face.
    pub face: u32,
    /// Width in texels (or filtered downsample width).
    pub w: u32,
    /// Height in texels (or filtered downsample height).
    pub h: u32,
    /// Fallback landing/arena offset `+ 1` (`0` = none).
    pub fb: u32,
    /// Byte length of the fallback landing buffer region.
    pub fb_len: u32,
    /// Number of rows from the top to land (`0` = all rows).
    pub rows: u32,
    /// Nonzero when reading a swizzled surface through a linear view.
    pub view: u32,
    /// Nonzero to preserve guest bytes on hot edge pages during landing.
    pub keep_hot: u32,
    /// Start guest PA of a required subrange when `keep_hot != 0` (`0` = none).
    pub need_pa: u32,
    /// Byte length of the required subrange when `keep_hot != 0` (`0` = none).
    pub need_len: u32,
    /// Nonzero for CPU readbacks requiring exact nearest texel sampling at
    /// render scales above 1x.
    pub exact: u32,
}

/// Full GPU draw state (render states, texture-stage states, fixed-function
/// transform, and flags).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct HleCmdState {
    /// Canonical render-state words (indices `0..57` hold pixel shader
    /// combiner state when [`Self::psh`] is nonzero).
    pub rs: [u32; HLE_RS_COUNT],
    /// Per-stage texture-stage-state words.
    pub tss: [[u32; HLE_TSS_COUNT]; HLE_TSS_STAGES],
    /// Combined world-view-projection matrix, column-major.
    pub mvp: [f32; 16],
    /// Vertex shader handle or FVF bitmask.
    pub fvf: u32,
    /// Render-target horizontal multisample scale.
    pub xs: u32,
    /// Render-target vertical multisample scale.
    pub ys: u32,
    /// Nonzero when `rs[0..57]` holds an active pixel shader combiner program.
    pub psh: u32,
    /// Nonzero when specular output (`oD1`/`oB1`) reaches the pixel stage.
    pub spec: u32,
    /// Nonzero when NV2A hardware antialiasing scales screen positions by
    /// `xs`/`ys`.
    pub aa: u32,
    /// Nonzero when depth outside near/far planes is clamped rather than
    /// clipped.
    pub zclamp: u32,
}

impl Default for HleCmdState {
    fn default() -> Self {
        Self {
            rs: [0; HLE_RS_COUNT],
            tss: [[0; HLE_TSS_COUNT]; HLE_TSS_STAGES],
            mvp: [0.0; 16],
            fvf: 0,
            xs: 0,
            ys: 0,
            psh: 0,
            spec: 0,
            aa: 0,
            zclamp: 0,
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<HleCmdState>() == HLE_STATE_WORDS * 4);
    assert!(std::mem::align_of::<HleCmdState>() == 4);
};

impl HleCmdState {
    /// Zero-copy read view of `self` as a flat `u32` word array matching
    /// [`Self::to_words`].
    #[inline]
    #[must_use]
    pub const fn as_words(&self) -> &[u32; HLE_STATE_WORDS] {
        // SAFETY: `HleCmdState` is `#[repr(C)]`, contains only `u32` and `f32`
        // fields with zero padding, and has verified size `HLE_STATE_WORDS * 4`
        // and alignment 4. Every bit pattern is valid for `u32`.
        unsafe { &*std::ptr::from_ref(self).cast::<[u32; HLE_STATE_WORDS]>() }
    }

    /// Zero-copy mutable view of `self` as a flat `u32` word array.
    #[inline]
    pub const fn as_words_mut(&mut self) -> &mut [u32; HLE_STATE_WORDS] {
        // SAFETY: `HleCmdState` is `#[repr(C)]`, contains only `u32` and `f32`
        // fields with zero padding, and has verified size `HLE_STATE_WORDS * 4`
        // and alignment 4. Every bit pattern is valid for both `u32` and `f32`.
        unsafe { &mut *std::ptr::from_mut(self).cast::<[u32; HLE_STATE_WORDS]>() }
    }

    /// Serializes all fields of `self` into a flat `u32` word array for
    /// chunked diffing.
    #[inline]
    #[must_use]
    #[expect(
        clippy::wrong_self_convention,
        reason = "large Copy struct passed by reference to avoid stack copy"
    )]
    pub const fn to_words(&self) -> [u32; HLE_STATE_WORDS] {
        *self.as_words()
    }

    /// Reconstructs an [`HleCmdState`] from a flat `u32` word array produced by
    /// [`Self::to_words`].
    #[inline]
    #[must_use]
    pub fn from_words(words: &[u32; HLE_STATE_WORDS]) -> Self {
        let mut st = Self::default();
        st.as_words_mut().copy_from_slice(words);
        st
    }

    /// Applies a partial state update produced by [`diff_state`].
    #[inline]
    pub fn apply_part(&mut self, part: &HleCmdStatePart) {
        let start = usize::from(part.word_off);
        let len = usize::from(part.word_len).min(HLE_STATE_PART_MAX_WORDS);
        if start >= HLE_STATE_WORDS || len == 0 {
            return;
        }
        let end = (start + len).min(HLE_STATE_WORDS);
        self.as_words_mut()[start..end].copy_from_slice(&part.words[..end - start]);
    }
}

/// Changed word slice of [`HleCmdState`], stored inline to avoid allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HleCmdStatePart {
    /// Starting word index within [`HleCmdState::to_words`].
    pub word_off: u16,
    /// Number of valid words in [`Self::words`].
    pub word_len: u16,
    /// Updated state words.
    pub words: [u32; HLE_STATE_PART_MAX_WORDS],
}

impl Default for HleCmdStatePart {
    fn default() -> Self {
        Self { word_off: 0, word_len: 0, words: [0; HLE_STATE_PART_MAX_WORDS] }
    }
}

/// Diffs `cur` against `last` in 64-byte (16-word) chunks, invoking `emit` for
/// the full state on the first call (`!*sent`) or for each changed run
/// thereafter, and updating `last` in place.
///
/// Returns the number of [`HleCmd::StatePart`] runs emitted (`0` on the initial
/// full-state send or when nothing changed).
pub fn diff_state(
    cur: &HleCmdState,
    last: &mut HleCmdState,
    sent: &mut bool,
    mut emit: impl FnMut(HleCmd),
) -> u32 {
    if !*sent {
        emit(HleCmd::State(Box::new(*cur)));
        *last = *cur;
        *sent = true;
        return 0;
    }

    let a = cur.as_words();
    let b = last.as_words();
    let nchunks = HLE_STATE_WORDS.div_ceil(HLE_STATE_CHUNK_WORDS);
    debug_assert!(nchunks <= 32);

    let mut diff_mask = 0u32;
    for chunk in 0..nchunks {
        let o = chunk * HLE_STATE_CHUNK_WORDS;
        let end = (o + HLE_STATE_CHUNK_WORDS).min(HLE_STATE_WORDS);
        let mut acc = 0u32;
        for k in o..end {
            acc |= a[k] ^ b[k];
        }
        if acc != 0 {
            diff_mask |= 1u32 << chunk;
        }
    }

    if diff_mask == 0 {
        return 0;
    }

    let last_words = last.as_words_mut();
    let mut runs = 0u32;
    while diff_mask != 0 {
        let i = diff_mask.trailing_zeros() as usize;
        let mut j = i + 1;
        while j < nchunks && ((diff_mask >> j) & 1) != 0 {
            j += 1;
        }
        diff_mask &= if j < 32 { !0u32 << j } else { 0 };

        let mut pos = i * HLE_STATE_CHUNK_WORDS;
        let run_end = (j * HLE_STATE_CHUNK_WORDS).min(HLE_STATE_WORDS);
        while pos < run_end {
            let take = (run_end - pos).min(HLE_STATE_PART_MAX_WORDS);
            let mut part = HleCmdStatePart {
                word_off: pos as u16,
                word_len: take as u16,
                ..Default::default()
            };
            part.words[..take].copy_from_slice(&a[pos..pos + take]);
            last_words[pos..pos + take].copy_from_slice(&a[pos..pos + take]);
            emit(HleCmd::StatePart(part));
            runs += 1;
            pos += take;
        }
    }
    runs
}

/// Texture definition payload (tightly packed texels staged in the upload
/// arena).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdTex {
    /// Front-end texture object ID.
    pub id: u32,
    /// Xbox `X_D3DFORMAT` format code of the staged texels.
    pub xfmt: u32,
    /// Original guest Xbox `X_D3DFORMAT` format code before software decoding
    /// or expansion (`0` means identical to `xfmt`).
    pub src_xfmt: u32,
    /// Width in texels.
    pub w: u32,
    /// Height in texels.
    pub h: u32,
    /// Depth in texels (`1` for 2D/cube).
    pub d: u32,
    /// Number of mipmap levels.
    pub levels: u32,
    /// Number of faces (`6` for cubemaps, `1` otherwise).
    pub faces: u32,
    /// Byte offset in the upload arena.
    pub arena_off: u32,
    /// Byte length in the upload arena.
    pub arena_len: u32,
}

/// Draw call payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HleCmdDraw {
    /// Vulkan primitive topology after conversion.
    pub prim: u32,
    /// Index count when `ib_off != u32::MAX`, else vertex count.
    pub count: u32,
    /// Vertex buffer byte offset in the arena (or guest PA for FVF zero-copy).
    pub vb_off: u32,
    /// Vertex buffer byte length.
    pub vb_len: u32,
    /// Vertex stride in bytes for FVF/immediate draws.
    pub stride: u32,
    /// 16-bit index buffer byte offset in the arena, or `u32::MAX` for none.
    pub ib_off: u32,
    /// Fixed-function FVF code.
    pub fvf: u32,
    /// Nonzero for immediate-mode layout (8 `vec4` per vertex at locations 0..7).
    pub imm: u32,
    /// Bound texture object IDs per stage (`0` = none).
    pub tex: [u32; HLE_TSS_STAGES],
    /// Bit `s`: no texture set on stage `s`.
    pub tex_unset: u32,
    /// Bit `s`: stage `s` uses linear (texel-coordinate) addressing.
    pub tex_lin: u32,
    /// Bit `s`: linear `D24S8` stage aliasing a 32-bit colour target's memory
    /// (depth stored in bytes A, R, G from high to low and stencil in B).
    pub tex_zcol: u32,
    /// Two bits per stage (`2*s..2*s+2`): byte-order / 8-bit channel swizzle
    /// (`HLE_DRAW_ORD_*`); bit `8 + s` is [`hle_draw_ord_xa`].
    pub tex_ord: u32,
    /// Linear stage `IMAGE_RECT` dimensions (`width << 16 | height`), `0` if
    /// unused.
    pub tex_rect: [u32; HLE_TSS_STAGES],
    /// Vertex program hash (from [`HleCmdVsh`]), or `0` for fixed function.
    pub vsh: u64,
    /// Arena byte offset of the 192 `vec4` vertex shader constants.
    pub consts_off: u32,
    /// `1 / depth_max` scale for vertex programs and W-buffering.
    pub zscale: f32,
    /// Constant vertex depth in `0..=1` for `MinZ == MaxZ` viewports (`< 0` =
    /// none).
    pub zconst: f32,
    /// Per-draw depth clip minimum in `0..=1` (`SET_CLIP_MIN`, `0.0` = full).
    pub zmin: f32,
    /// Per-draw depth clip maximum in `0..=1` (`SET_CLIP_MAX`, `1.0` = full).
    pub zmax: f32,
    /// Bit `i`: binding `i` is read in place from guest RAM; bit 31 is
    /// [`HLE_DRAW_GUEST_FVF`].
    pub guest_vb: u32,
    /// Number of explicit bindings (`> 0` replaces `fvf`/`vb_off`/`stride`).
    pub nbind: u32,
    /// Arena offset or guest PA per binding.
    pub bind_off: [u32; HLE_DRAW_MAX_BIND],
    /// Stride in bytes per binding.
    pub bind_stride: [u32; HLE_DRAW_MAX_BIND],
    /// Packed attribute descriptor per location (`fmt | binding << 8 | offset << 16`).
    pub attr: [u32; HLE_DRAW_ATTRS],
    /// Fixed-function UBO arena offset, or [`HLE_DRAW_NO_UBO`].
    pub ff_ubo: u32,
    /// Enabled fixed-function light count, types, and [`HLE_DRAW_LIT_DATA`].
    pub ff_lights: u32,
    /// Debug marker (`1` = push-buffer draw).
    pub dbg: u32,
    /// Arena offset `+ 1` of current diffuse `vec4` for FVF draws without a
    /// diffuse stream (`0` = none).
    pub diffuse_cur: u32,
    /// `1 / wfar` for untransformed fixed-function W-buffering (`0` = keep z).
    pub wscale: f32,
    /// Nonzero when [`Self::fog_carry`] holds carried `oFog.x` values for a
    /// vertex program that does not write `oFog`.
    pub fog_carry_on: u32,
    /// Last 6 carried fog values indexed by `vertex_index % 6` (`NaN` = unset).
    pub fog_carry: [f32; 6],
    /// Nonzero for perspective-free 2D draws (`1` in front of scene, `2` at a
    /// depth without a depth test; console-pixel snapping above 1x).
    pub flat2d: u32,
    /// Nonzero when all vertices share a single `w` (no perspective; depths
    /// reach the buffer directly).
    pub one_w: u32,
    /// Nonzero when an antialiased draw aligns sample positions with a shared
    /// non-AA depth buffer or depth-only pass.
    pub aa_corner: u32,
    /// Bit `s`: stage `s` is one of a multi-tap filter's taps reading a colour
    /// target; [`hle_draw_tap1`] and [`hle_draw_soft`] mark single-tap and
    /// Gaussian-blur stages.
    pub taps: u32,
    /// Bit `s`: stage `s` wraps along X while sampling only within `[0, 1]`
    /// (clamped at edges); bit `4 + s`: same along Y.
    pub tex_edge: u32,
    /// Point size register (`SET_POINT_SIZE`, in `1/8` pixels) used for point
    /// lists when a vertex program does not write `oPts` (`0` = 1 pixel).
    pub psize: u32,
    /// Non-zero when the color target is bound as `X8R8G8B8` over an `A8R8G8B8`
    /// image (alpha blended as `1.0` and target alpha writes masked off).
    pub rt_xa: u32,
    /// Guest address of the draw's vertex positions (`0` = inline/unknown) so
    /// multi-pass draws over the same mesh can be correlated.
    pub mesh: u32,
    /// Nonzero when the 16-bit index buffer separates joined triangle strips
    /// with `0xFFFF` primitive-restart indices (requires dynamic primitive
    /// restart).
    pub restart: u32,
}

impl Default for HleCmdDraw {
    fn default() -> Self {
        Self {
            prim: 0,
            count: 0,
            vb_off: 0,
            vb_len: 0,
            stride: 0,
            ib_off: u32::MAX,
            fvf: 0,
            imm: 0,
            tex: [0; HLE_TSS_STAGES],
            tex_unset: 0,
            tex_lin: 0,
            tex_zcol: 0,
            tex_ord: 0,
            tex_rect: [0; HLE_TSS_STAGES],
            vsh: 0,
            consts_off: 0,
            zscale: 0.0,
            zconst: -1.0,
            zmin: 0.0,
            zmax: 1.0,
            guest_vb: 0,
            nbind: 0,
            bind_off: [0; HLE_DRAW_MAX_BIND],
            bind_stride: [0; HLE_DRAW_MAX_BIND],
            attr: [0; HLE_DRAW_ATTRS],
            ff_ubo: HLE_DRAW_NO_UBO,
            ff_lights: 0,
            dbg: 0,
            diffuse_cur: 0,
            wscale: 0.0,
            fog_carry_on: 0,
            fog_carry: [f32::NAN; 6],
            flat2d: 0,
            one_w: 0,
            aa_corner: 0,
            taps: 0,
            tex_edge: 0,
            psize: 0,
            rt_xa: 0,
            mesh: 0,
            restart: 0,
        }
    }
}

/// Continuation of the preceding draw with shifted vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdDrawMore {
    /// Vertex offset relative to the run's first draw.
    pub delta: i32,
    /// Number of vertices to draw.
    pub count: u32,
}

/// Vertex shader microcode definition payload.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HleCmdVsh {
    /// Program hash referenced by [`HleCmdDraw::vsh`].
    pub hash: u64,
    /// Microcode instruction slots (4 dwords each).
    pub slots: Box<[[u32; 4]]>,
}

/// Visibility test completion payload.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdVis {
    /// Visibility test index, or [`HLE_VIS_NO_INDEX`].
    pub index: u32,
    /// Supersampling divisor (samples per guest pixel).
    pub div: u32,
    /// Guest physical address of the visibility report (`0` = none).
    pub report: u32,
    /// Expected completion token.
    pub expect: u64,
}

/// Display gamma ramp payload (`red`, `green`, `blue` 256-entry LUTs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HleCmdGamma {
    /// Nonzero to apply immediately rather than at the next swap.
    pub immediate: u32,
    /// RGB gamma lookup tables `[channel][entry]`.
    pub rgb: [[u8; 256]; 3],
}

impl Default for HleCmdGamma {
    fn default() -> Self {
        Self { immediate: 0, rgb: [[0; 256]; 3] }
    }
}

/// Video overlay update payload.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HleCmdOverlay {
    /// Nonzero to enable the overlay, `0` to hide it.
    pub on: u32,
    /// Arena byte offset of `w x h` `B8G8R8A8` overlay texels.
    pub arena_off: u32,
    /// Overlay image width in pixels.
    pub w: u32,
    /// Overlay image height in pixels.
    pub h: u32,
    /// Source rectangle `[left, top, right, bottom]`.
    pub src: [i32; 4],
    /// Destination rectangle `[left, top, right, bottom]` in back-buffer pixels.
    pub dst: [i32; 4],
    /// Back-buffer width in pixels.
    pub fb_w: u32,
    /// Back-buffer height in pixels.
    pub fb_h: u32,
    /// Nonzero when colour keying is enabled.
    pub ckey: u32,
    /// Colour key RGB reference in `[0, 1]`.
    pub key: [f32; 3],
    /// Colour key per-channel tolerance in `[0, 1]`.
    pub tol: [f32; 3],
}

/// Depth-stencil surface reinterpreted as colour texels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdZRead {
    /// Destination colour surface object ID.
    pub dst: u32,
    /// Source depth-stencil surface object ID.
    pub src: u32,
    /// Byte index (`0..=3`) per RGBA channel, `4` for constant `1.0`, or
    /// `map[0] == HLE_ZREAD_HALVES`.
    pub map: [u8; 4],
}

/// Colour surface words reinterpreted into a depth-stencil surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HleCmdZWrite {
    /// Destination depth-stencil surface object ID.
    pub dst: u32,
    /// Source 32-bit colour surface object ID.
    pub src: u32,
    /// Nonzero to copy only the low byte into stencil while preserving depth.
    pub stencil: u32,
}

/// Typed command sent from the decoder front end to the render back end.
///
/// Large, infrequent commands (`DeviceCreate`, `DeviceReset`, `State`, `Gamma`)
/// are boxed so the enum stays compact and hot commands (`Draw`, `DrawMore`,
/// `StatePart`, `Tex`, etc.) incur zero heap allocation.
#[derive(Clone, Debug, PartialEq)]
pub enum HleCmd {
    /// Create the rendering device.
    DeviceCreate(Box<HleCmdDevice>),
    /// Reset the rendering device.
    DeviceReset(Box<HleCmdDevice>),
    /// Create a surface object.
    ObjCreate(HleCmdObj),
    /// Schedule deferred destruction of a surface object.
    ObjDestroy(HleCmdObjDestroy),
    /// Bind colour and depth-stencil render targets.
    SetRt(HleCmdSetRt),
    /// Update viewport and scissor clip rectangle.
    Viewport(HleCmdViewport),
    /// Clear bound render targets.
    Clear(HleCmdClear),
    /// Copy or resolve rectangles between surfaces.
    Copy(HleCmdCopy),
    /// Upload CPU-written rows into a surface.
    Upload(HleCmdUpload),
    /// Present a frame.
    Swap(HleCmdSwap),
    /// Signal a timeline fence.
    Kick(HleCmdFence),
    /// Read back a surface.
    Readback(HleCmdReadback),
    /// Replace the full draw state.
    State(Box<HleCmdState>),
    /// Apply a changed slice of the draw state.
    StatePart(HleCmdStatePart),
    /// Define a texture object from staged arena bytes.
    Tex(HleCmdTex),
    /// Issue a draw call.
    Draw(HleCmdDraw),
    /// Repeat the previous draw with shifted vertices.
    DrawMore(HleCmdDrawMore),
    /// Define a vertex shader program.
    Vsh(HleCmdVsh),
    /// Start a visibility test query.
    VisBegin,
    /// End a visibility test query.
    VisEnd(HleCmdVis),
    /// Update the display gamma ramp.
    Gamma(Box<HleCmdGamma>),
    /// Update or hide the video overlay.
    Overlay(HleCmdOverlay),
    /// Convert a depth-stencil surface into colour texels.
    ZRead(HleCmdZRead),
    /// Convert a colour surface into depth-stencil words.
    ZWrite(HleCmdZWrite),
}

impl HleCmd {
    /// Returns the [`HleOp`] opcode corresponding to this command.
    #[must_use]
    pub const fn op(&self) -> HleOp {
        match self {
            Self::DeviceCreate(_) => HleOp::DeviceCreate,
            Self::DeviceReset(_) => HleOp::DeviceReset,
            Self::ObjCreate(_) => HleOp::ObjCreate,
            Self::ObjDestroy(_) => HleOp::ObjDestroy,
            Self::SetRt(_) => HleOp::SetRt,
            Self::Viewport(_) => HleOp::Viewport,
            Self::Clear(_) => HleOp::Clear,
            Self::Copy(_) => HleOp::Copy,
            Self::Upload(_) => HleOp::Upload,
            Self::Swap(_) => HleOp::Swap,
            Self::Kick(_) => HleOp::Kick,
            Self::Readback(_) => HleOp::Readback,
            Self::State(_) => HleOp::State,
            Self::StatePart(_) => HleOp::StatePart,
            Self::Tex(_) => HleOp::Tex,
            Self::Draw(_) => HleOp::Draw,
            Self::DrawMore(_) => HleOp::DrawMore,
            Self::Vsh(_) => HleOp::Vsh,
            Self::VisBegin => HleOp::VisBegin,
            Self::VisEnd(_) => HleOp::VisEnd,
            Self::Gamma(_) => HleOp::Gamma,
            Self::Overlay(_) => HleOp::Overlay,
            Self::ZRead(_) => HleOp::ZRead,
            Self::ZWrite(_) => HleOp::ZWrite,
        }
    }

    /// Estimated wire byte weight of this command, used to match the lazy-wake
    /// batching threshold of the render thread.
    #[must_use]
    pub fn wire_bytes(&self) -> usize {
        match self {
            Self::DeviceCreate(_) | Self::DeviceReset(_) => 288,
            Self::ObjCreate(_) => 56,
            Self::ObjDestroy(_) => 24,
            Self::SetRt(_) => 16,
            Self::Viewport(_) => 64,
            Self::Clear(_) => 160,
            Self::Copy(_) => 216,
            Self::Upload(_) => 224,
            Self::Swap(_) => 40,
            Self::Kick(_) => 16,
            Self::Readback(_) => 64,
            Self::State(_) => HLE_STATE_WORDS * 4 + 8,
            Self::StatePart(p) => usize::from(p.word_len) * 4 + 16,
            Self::Tex(_) => 48,
            Self::Draw(_) => 368,
            Self::DrawMore(_) => 16,
            Self::Vsh(v) => v.slots.len() * 16 + 24,
            Self::VisBegin => 8,
            Self::VisEnd(_) => 32,
            Self::Gamma(_) => 784,
            Self::Overlay(_) => 88,
            Self::ZRead(_) => 24,
            Self::ZWrite(_) => 16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_diff_round_trips_every_field() {
        let mut cur = HleCmdState::default();
        cur.rs[0] = 0x1122_3344;
        cur.rs[HLE_RS_COUNT - 1] = 0xDEAD_BEEF;
        cur.tss[2][15] = 0xCAFE_BABE;
        cur.mvp[0] = 1.0;
        cur.mvp[15] = -2.5;
        cur.fvf = 0x142;
        cur.xs = 2;
        cur.ys = 2;
        cur.psh = 1;
        cur.spec = 1;
        cur.aa = 1;
        cur.zclamp = 1;

        let mut last = HleCmdState::default();
        let mut sent = false;
        let mut back = HleCmdState::default();

        let runs = diff_state(&cur, &mut last, &mut sent, |cmd| match cmd {
            HleCmd::State(s) => back = *s,
            other => panic!("expected full state, got {:?}", other.op()),
        });
        assert_eq!(runs, 0);
        assert!(sent);
        assert_eq!(back, cur);

        // No change emits nothing.
        let mut count = 0;
        let runs = diff_state(&cur, &mut last, &mut sent, |_| count += 1);
        assert_eq!(runs, 0);
        assert_eq!(count, 0);

        // Mutate two disjoint regions and verify partial diffing reconstructs exact state.
        cur.rs[57] = 0x0203;
        cur.tss[3][30] = 0xAABB_CCDD;
        cur.zclamp = 0;
        let mut parts = Vec::new();
        let runs = diff_state(&cur, &mut last, &mut sent, |cmd| match cmd {
            HleCmd::StatePart(p) => parts.push(p),
            other => panic!("expected StatePart, got {:?}", other.op()),
        });
        assert!(runs >= 2);
        assert_eq!(parts.len(), runs as usize);
        for p in &parts {
            back.apply_part(p);
        }
        assert_eq!(back, cur);
    }
}
