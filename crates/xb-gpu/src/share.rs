//! The picture for a front end that draws it itself: in buffers that its
//! OpenGL imports, so the picture never leaves the GPU, or as pixels.
//!
//! **One pass a picture.** The newest front frame (the display image the
//! title flipped to, `vk/display.h`) is read by one compute dispatch on the
//! renderer's queue, under its lock. With FXAA on (the setting
//! [`crate::Gpu::set_fxaa`]) it is FXAA 3.11 Quality (Timothy Lottes) as
//! PCSX2 tunes it, the presenter's, at the frame's size. Then the display's
//! gamma ramp, which the Xbox applies at scanout. The pass writes RGBA rows,
//! eight bits each and alpha 255, the top row first, into a buffer: one that
//! is shared ([`crate::Gpu::shared_picture`]) or one of ours that the host
//! reads ([`crate::Gpu::read_picture`], [`crate::Gpu::read_picture_now`]).
//!
//! **What is new.** A frame is taken once its writes are submitted (queue
//! order then puts the pass after them, and each writer of a display image
//! ends with a barrier over all later commands of the queue). The frame
//! taken last, with the same FXAA setting and the same gamma ramp, is "the
//! same as before": no pass and no picture. A frame that is front before
//! its writes are submitted is taken at the call after its work completes.
//!
//! **Waking.** [`State::wake`] is called by the renderer when a frame becomes
//! the front one, when the front one's work completes, and when the gamma
//! ramp changes (`hle_host_frame_front`), and calls the front end's waker.
//!
//! The shared buffers and the protocol of the two semaphores are in
//! [`Shared`]. Nothing here is part of the console's state, and it changes
//! nothing that the title sees.

use std::ffi::{CString, c_void};
#[cfg(unix)]
use std::os::fd::{FromRawFd, OwnedFd};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::{Duration, Instant};

use ash::vk::{self, Handle};

use crate::ffi::{self, HleDispFrame};
use crate::nv2a::lock;
use crate::os;

/// One buffer of the GPU's memory that the front end imports once. Its
/// pictures ([`SharedPicture`]) are rows of RGBA, eight bits each, the top
/// row first.
///
/// The memory is a dedicated allocation, exported as an opaque file
/// descriptor (`VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT`, OpenGL's
/// `GL_HANDLE_TYPE_OPAQUE_FD_EXT`), and so are its two binary semaphores.
/// Whoever imports a descriptor owns it then.
#[cfg(unix)]
#[derive(Debug)]
pub struct SharedBuffer {
    /// Its number, which [`SharedPicture::id`] names. One [`crate::Gpu`]
    /// never uses a number twice.
    pub id: u32,
    /// The memory.
    pub memory: OwnedFd,
    /// The allocation's size in bytes (`glImportMemoryFdEXT`'s).
    pub allocation: u64,
    /// The buffer's own size in bytes, from offset 0 of the memory
    /// (`glBufferStorageMemEXT`'s).
    pub size: u64,
    /// Whether the memory is a dedicated allocation of the buffer
    /// (`GL_DEDICATED_MEMORY_OBJECT_EXT`): always.
    pub dedicated: bool,
    /// Signaled by the GPU when a picture in the buffer is done.
    pub ready: OwnedFd,
    /// Signaled by the front end when it no longer reads the buffer.
    pub released: OwnedFd,
}

/// A picture in a [`SharedBuffer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedPicture {
    /// The buffer's [`SharedBuffer::id`].
    pub id: u32,
    /// Its dots in a row, and its rows: the frame's, which include the
    /// render scale.
    pub size: (u32, u32),
    /// Where its first row starts in the buffer, in bytes: 0.
    pub offset: u64,
    /// From the start of one row to the next, in bytes: four bytes a dot,
    /// rounded up to a multiple of 256.
    pub stride: u32,
}

/// What [`crate::Gpu::shared_picture`] gives.
///
/// **What the front end does,** exactly, as forge-app's `Screen::share` and
/// `Screen::shared` describe it:
/// - When `buffers` is not empty: it waits for its own work (`glFinish`),
///   drops every buffer that it had without signaling anything, and imports
///   these. `picture` is in one of them then.
/// - For a picture in buffer B: it waits on `ready(B)` **once,** before it
///   first reads that picture, also if it never shows it.
/// - When it shows anything else after it (another shared picture, pixels,
///   or the next set of buffers), it signals `released(B)` **once** and
///   flushes. On `picture: None` it keeps showing B and signals nothing.
/// - It stops using all buffers before sharing is turned off
///   ([`crate::Gpu::share_pictures`]) or the GPU is shut down.
///
/// The GPU writes a picture only into a buffer that is not the one handed
/// out last. Before it writes one that it handed out before, its submission
/// waits on `released` and takes the buffer back from
/// `VK_QUEUE_FAMILY_EXTERNAL`; after writing, the same submission gives it
/// to `VK_QUEUE_FAMILY_EXTERNAL` and signals `ready`. So a buffer handed out
/// by one call is given back before the call after the next one.
///
/// **No picture is late:** the frame is complete or submitted when it is
/// taken, and the front end waits on `ready` on the GPU.
#[cfg(unix)]
#[derive(Debug, Default)]
pub struct Shared {
    /// A new set of buffers, which the front end imports before it shows
    /// `picture`; empty when the set it has goes on.
    pub buffers: Vec<SharedBuffer>,
    /// The new picture, or `None` for "the same as before" (or nothing to
    /// show yet).
    pub picture: Option<SharedPicture>,
}

/// Bytes from one shared row to the next: four a dot, rounded up to 256,
/// where every OpenGL and Vulkan driver can start a row.
#[must_use]
pub const fn stride(width: u32) -> u32 {
    (width * 4).next_multiple_of(256)
}

/// How many shared buffers there are: the front end shows one, the GPU
/// writes another, and the third is given back meanwhile.
#[cfg(unix)]
const BUFFERS: usize = 3;

/// Passes in flight: each has its command buffer, fence, descriptor set and
/// share of the ramp buffer.
const RING: usize = 3;

/// A pass's share of the ramp buffer (768 bytes used), a multiple of every
/// device's storage-buffer offset alignment.
const RAMP_BYTES: u64 = 1024;

/// How long a wait for our own pass may take before it is an error.
const FENCE_NS: u64 = 2_000_000_000;

/// The usage of the buffers the pass writes.
const OUT_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_SRC.as_raw(),
);

/// The pass: the front frame (binding 0) through FXAA (flags bit 0) and the
/// ramp (binding 1, bit 1: 768 bytes, red's 256 first) into rows of `stride`
/// words (binding 2). FXAA is the presenter's, word for word, with the
/// fragment's coordinate given as an argument.
const SHADER: &str = r#"#version 450
layout(local_size_x = 8, local_size_y = 8) in;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1, std430) readonly buffer Ramp { uint w[192]; } g;
layout(set = 0, binding = 2, std430) writeonly buffer Out { uint px[]; } o;
layout(push_constant) uniform P { uvec2 size; uint stride; uint flags; } pc;
uint lut(uint i) {
  return (g.w[i >> 2] >> ((i & 3u) * 8u)) & 0xFFu;
}
const float EDGE_THRESHOLD = 0.063, EDGE_THRESHOLD_MIN = 0.0, SUBPIX = 0.0;
const float STEP[12] = float[12](1.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0, 8.0);
float luma(vec3 c) { return dot(c, vec3(0.2126729, 0.7151522, 0.0721750)); }
float luma_at(vec2 p) { return luma(textureLod(u_tex, p, 0.0).rgb); }
#define LUMA_OFF(x, y) luma(textureLodOffset(u_tex, posM, 0.0, ivec2(x, y)).rgb)
vec3 fxaa(vec2 posM) {
  vec2 rcp = 1.0 / vec2(textureSize(u_tex, 0));
  vec3 rgbM = textureLod(u_tex, posM, 0.0).rgb;
  float lumaM = luma(rgbM);
  float lumaS = LUMA_OFF(0, 1), lumaE = LUMA_OFF(1, 0), lumaN = LUMA_OFF(0, -1), lumaW = LUMA_OFF(-1, 0);
  float rangeMax = max(max(lumaN, lumaW), max(lumaE, max(lumaS, lumaM)));
  float rangeMin = min(min(lumaN, lumaW), min(lumaE, min(lumaS, lumaM)));
  float range = rangeMax - rangeMin;
  if (range < max(EDGE_THRESHOLD_MIN, rangeMax * EDGE_THRESHOLD)) {
    return rgbM;
  }
  float lumaNW = LUMA_OFF(-1, -1), lumaSE = LUMA_OFF(1, 1), lumaNE = LUMA_OFF(1, -1), lumaSW = LUMA_OFF(-1, 1);
  float lumaNS = lumaN + lumaS, lumaWE = lumaW + lumaE;
  float edgeHorz = abs(-2.0 * lumaW + lumaNW + lumaSW) + 2.0 * abs(-2.0 * lumaM + lumaNS) +
                   abs(-2.0 * lumaE + lumaNE + lumaSE);
  float edgeVert = abs(-2.0 * lumaS + lumaSW + lumaSE) + 2.0 * abs(-2.0 * lumaM + lumaWE) +
                   abs(-2.0 * lumaN + lumaNW + lumaNE);
  bool horzSpan = edgeHorz >= edgeVert;
  float subpixA = 2.0 * (lumaNS + lumaWE) + (lumaNW + lumaSW + lumaNE + lumaSE);
  float lengthSign = horzSpan ? rcp.y : rcp.x;
  if (!horzSpan) {
    lumaN = lumaW;
    lumaS = lumaE;
  }
  float subpixB = subpixA * (1.0 / 12.0) - lumaM;
  float gradientN = lumaN - lumaM, gradientS = lumaS - lumaM;
  float lumaNN = lumaN + lumaM, lumaSS = lumaS + lumaM;
  bool pairN = abs(gradientN) >= abs(gradientS);
  float gradient = max(abs(gradientN), abs(gradientS));
  if (pairN) lengthSign = -lengthSign;
  float subpixC = clamp(abs(subpixB) / range, 0.0, 1.0);
  vec2 offNP = horzSpan ? vec2(rcp.x, 0.0) : vec2(0.0, rcp.y);
  vec2 posB = posM;
  if (horzSpan) posB.y += lengthSign * 0.5; else posB.x += lengthSign * 0.5;
  vec2 posN = posB - offNP, posP = posB + offNP;
  float subpixF = (-2.0 * subpixC + 3.0) * subpixC * subpixC;
  if (!pairN) lumaNN = lumaSS;
  float gradientScaled = gradient * 0.25;
  bool lumaMLTZero = lumaM - lumaNN * 0.5 < 0.0;
  float lumaEndN = luma_at(posN) - lumaNN * 0.5, lumaEndP = luma_at(posP) - lumaNN * 0.5;
  bool doneN = abs(lumaEndN) >= gradientScaled, doneP = abs(lumaEndP) >= gradientScaled;
  if (!doneN) posN -= offNP * STEP[0];
  if (!doneP) posP += offNP * STEP[0];
  for (int i = 1; i < 12 && !(doneN && doneP); i++) {
    if (!doneN) lumaEndN = luma_at(posN) - lumaNN * 0.5;
    if (!doneP) lumaEndP = luma_at(posP) - lumaNN * 0.5;
    doneN = abs(lumaEndN) >= gradientScaled;
    doneP = abs(lumaEndP) >= gradientScaled;
    if (!doneN) posN -= offNP * STEP[i];
    if (!doneP) posP += offNP * STEP[i];
  }
  float dstN = horzSpan ? posM.x - posN.x : posM.y - posN.y;
  float dstP = horzSpan ? posP.x - posM.x : posP.y - posM.y;
  bool goodSpan = dstN < dstP ? (lumaEndN < 0.0) != lumaMLTZero : (lumaEndP < 0.0) != lumaMLTZero;
  float pixelOffset = goodSpan ? 0.5 - min(dstN, dstP) / (dstN + dstP) : 0.0;
  float offset = max(pixelOffset, subpixF * subpixF * SUBPIX);
  if (horzSpan) posM.y += offset * lengthSign; else posM.x += offset * lengthSign;
  return textureLod(u_tex, posM, 0.0).rgb;
}
void main() {
  uvec2 p = gl_GlobalInvocationID.xy;
  if (p.x >= pc.size.x || p.y >= pc.size.y) {
    return;
  }
  vec3 c = (pc.flags & 1u) != 0u ? fxaa((vec2(p) + 0.5) / vec2(pc.size))
                                 : texelFetch(u_tex, ivec2(p), 0).rgb;
  uvec3 v = uvec3(clamp(c, 0.0, 1.0) * 255.0 + 0.5);
  if ((pc.flags & 2u) != 0u) {
    v = uvec3(lut(v.r), lut(256u + v.g), lut(512u + v.b));
  }
  o.px[p.y * pc.stride + p.x] = v.r | (v.g << 8) | (v.b << 16) | 0xFF000000u;
}
"#;

/// `HLE_SHADER_COMPUTE` (`shader/glsl_compile.h`).
const HLE_SHADER_COMPUTE: i32 = 2;

/// A front end's waker.
pub(crate) type Waker = Arc<dyn Fn() + Send + Sync>;

/// What a picture is made of: the frame (the display's generation and the
/// frame's timeline value), the FXAA setting and the ramp's sequence number.
/// The same key is the same picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    display: u32,
    value: u64,
    fxaa: bool,
    ramp: u32,
}

/// Everything of this module in the process's GPU (`ffi::Shared`).
#[derive(Default)]
pub(crate) struct State {
    pass: Mutex<Option<Pass>>,
    waker: RwLock<Option<Waker>>,
}

impl State {
    /// Calls the front end's waker, if it has one.
    pub(crate) fn wake(&self) {
        let waker = self.waker.read().unwrap_or_else(PoisonError::into_inner).clone();
        if let Some(wake) = waker {
            wake();
        }
    }

    /// Replaces the front end's waker.
    pub(crate) fn set_waker(&self, wake: Option<Waker>) {
        *self.waker.write().unwrap_or_else(PoisonError::into_inner) = wake;
    }
}

/// The renderer's device as ash sees it: the same instance, device and queue,
/// with function tables of our own.
struct Vk {
    _entry: ash::Entry,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    kinds: vk::PhysicalDeviceMemoryProperties,
    #[cfg(unix)]
    memory_fd: ash::khr::external_memory_fd::Device,
    #[cfg(unix)]
    semaphore_fd: ash::khr::external_semaphore_fd::Device,
    /// The device's UUID and its driver's.
    uuids: ([u8; 16], [u8; 16]),
    /// Why pictures cannot be shared on this device; `None` when they can.
    no_share: Option<String>,
}

impl Vk {
    /// The renderer's device, once it exists.
    fn new() -> Result<Vk, String> {
        let mut inst: *mut c_void = std::ptr::null_mut();
        let (mut phys, mut dev, mut queue) = (inst, inst, inst);
        let mut family = 0u32;
        // SAFETY: every pointer is valid for one write.
        if !unsafe { ffi::hle_vk_handles(&mut inst, &mut phys, &mut dev, &mut queue, &mut family) }
        {
            return Err("the renderer has no Vulkan device yet".into());
        }
        let mut uuids = ([0u8; 16], [0u8; 16]);
        // SAFETY: both arrays are valid for 16 bytes; the device exists.
        let fd_share = unsafe { ffi::hle_vk_ids(&mut uuids.0, &mut uuids.1) };
        // SAFETY: loads the Vulkan library the renderer's device came from;
        // nothing else is initialized by it.
        let entry = unsafe { crate::headless::load_entry() }
            .map_err(|e| format!("no Vulkan library: {e}"))?;
        // SAFETY: the renderer's instance and device live until the process
        // ends; this loads function tables for them, nothing more.
        let (instance, device) = unsafe {
            let instance = ash::Instance::load(
                entry.static_fn(),
                vk::Instance::from_raw(inst as usize as u64),
            );
            let device =
                ash::Device::load(instance.fp_v1_0(), vk::Device::from_raw(dev as usize as u64));
            (instance, device)
        };
        let physical = vk::PhysicalDevice::from_raw(phys as usize as u64);
        // SAFETY: the physical device is the instance's.
        let kinds = unsafe { instance.get_physical_device_memory_properties(physical) };
        let no_share = Self::why_no_share(&instance, physical, fd_share);
        Ok(Vk {
            #[cfg(unix)]
            memory_fd: ash::khr::external_memory_fd::Device::new(&instance, &device),
            #[cfg(unix)]
            semaphore_fd: ash::khr::external_semaphore_fd::Device::new(&instance, &device),
            _entry: entry,
            device,
            queue: vk::Queue::from_raw(queue as usize as u64),
            family,
            kinds,
            uuids,
            no_share,
        })
    }

    /// Why buffers and binary semaphores of this device cannot be exported as
    /// opaque file descriptors, or `None`.
    fn why_no_share(
        instance: &ash::Instance,
        physical: vk::PhysicalDevice,
        fd_share: bool,
    ) -> Option<String> {
        if !cfg!(unix) {
            return Some("sharing by file descriptors is not built on this platform".into());
        }
        if !fd_share {
            return Some(
                "the device has no VK_KHR_external_memory_fd and VK_KHR_external_semaphore_fd"
                    .into(),
            );
        }
        let info = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(OUT_USAGE)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD);
        let mut buffer = vk::ExternalBufferProperties::default();
        let semaphore_info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD);
        let mut semaphore = vk::ExternalSemaphoreProperties::default();
        // SAFETY: Vulkan 1.1 queries (the renderer's floor) of the instance's
        // device, into structures that live until they return.
        unsafe {
            instance.get_physical_device_external_buffer_properties(physical, &info, &mut buffer);
            instance.get_physical_device_external_semaphore_properties(
                physical,
                &semaphore_info,
                &mut semaphore,
            );
        }
        if !buffer
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::EXPORTABLE)
        {
            return Some("its buffers cannot be exported as opaque file descriptors".into());
        }
        if !semaphore
            .external_semaphore_features
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
        {
            return Some(
                "its binary semaphores cannot be exported as opaque file descriptors".into(),
            );
        }
        None
    }

    /// A memory type of `bits` with all of `want`, and `prefer` too where
    /// one has it.
    fn kind(
        &self,
        bits: u32,
        want: vk::MemoryPropertyFlags,
        prefer: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let types = &self.kinds.memory_types[..self.kinds.memory_type_count as usize];
        let fits = |i: usize, flags: vk::MemoryPropertyFlags| {
            bits >> i & 1 == 1 && types[i].property_flags.contains(flags)
        };
        (0..types.len())
            .find(|&i| fits(i, want | prefer))
            .or_else(|| (0..types.len()).find(|&i| fits(i, want)))
            .map(|i| i as u32)
    }

    /// A buffer of `size` bytes in memory the host maps, mapped: cached
    /// where the device has such memory when the host reads it, coherent
    /// when it writes it (`read` false).
    fn host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        read: bool,
    ) -> Result<Buffer, String> {
        let d = &self.device;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        // SAFETY: `info` is complete; every object made here is destroyed on
        // the failure paths, or owned by the result.
        unsafe {
            let buffer = d.create_buffer(&info, None).map_err(|e| format!("a buffer: {e}"))?;
            let needs = d.get_buffer_memory_requirements(buffer);
            let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
            let (want, prefer) = if read {
                (visible, vk::MemoryPropertyFlags::HOST_CACHED)
            } else {
                (visible | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::empty())
            };
            let Some(kind) = self.kind(needs.memory_type_bits, want, prefer) else {
                d.destroy_buffer(buffer, None);
                return Err("no memory the host can read".into());
            };
            let coherent = self.kinds.memory_types[kind as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind);
            let memory = match d.allocate_memory(&info, None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(format!("{size} bytes of host memory: {e}"));
                }
            };
            let mapped = d.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                d.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
            });
            match mapped {
                Ok(map) => Ok(Buffer {
                    buffer,
                    memory,
                    size,
                    allocation: needs.size,
                    map: map.cast(),
                    coherent,
                }),
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    Err(format!("mapping host memory: {e}"))
                }
            }
        }
    }

    /// A buffer of `size` bytes in a dedicated allocation of the device's own
    /// memory, exported as an opaque file descriptor.
    #[cfg(unix)]
    fn exported_buffer(&self, size: u64) -> Result<(Buffer, OwnedFd), String> {
        let d = &self.device;
        let opaque = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
        let mut outside = vk::ExternalMemoryBufferCreateInfo::default().handle_types(opaque);
        let info =
            vk::BufferCreateInfo::default().size(size).usage(OUT_USAGE).push_next(&mut outside);
        // SAFETY: the structures are complete and live until each call
        // returns; every object made here is destroyed on the failure paths,
        // or owned by the result. The descriptor `vkGetMemoryFdKHR` gives is
        // a new one, ours to own.
        unsafe {
            let buffer =
                d.create_buffer(&info, None).map_err(|e| format!("a shared buffer: {e}"))?;
            let needs = d.get_buffer_memory_requirements(buffer);
            let Some(kind) = self.kind(
                needs.memory_type_bits,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
                vk::MemoryPropertyFlags::empty(),
            ) else {
                d.destroy_buffer(buffer, None);
                return Err("no device memory for a shared buffer".into());
            };
            let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            let mut export = vk::ExportMemoryAllocateInfo::default().handle_types(opaque);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(needs.size)
                .memory_type_index(kind)
                .push_next(&mut dedicated)
                .push_next(&mut export);
            let memory = match d.allocate_memory(&info, None) {
                Ok(m) => m,
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    return Err(format!("{size} bytes of shared memory: {e}"));
                }
            };
            let fd = d.bind_buffer_memory(buffer, memory, 0).and_then(|()| {
                self.memory_fd.get_memory_fd(
                    &vk::MemoryGetFdInfoKHR::default().memory(memory).handle_type(opaque),
                )
            });
            match fd {
                Ok(fd) => Ok((
                    Buffer {
                        buffer,
                        memory,
                        size,
                        allocation: needs.size,
                        map: std::ptr::null_mut(),
                        coherent: true,
                    },
                    OwnedFd::from_raw_fd(fd),
                )),
                Err(e) => {
                    d.destroy_buffer(buffer, None);
                    d.free_memory(memory, None);
                    Err(format!("exporting a shared buffer: {e}"))
                }
            }
        }
    }

    /// A binary semaphore, exported as an opaque file descriptor.
    #[cfg(unix)]
    fn exported_semaphore(&self) -> Result<(vk::Semaphore, OwnedFd), String> {
        let opaque = vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD;
        let mut export = vk::ExportSemaphoreCreateInfo::default().handle_types(opaque);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut export);
        // SAFETY: as in `exported_buffer`.
        unsafe {
            let made = self
                .device
                .create_semaphore(&info, None)
                .map_err(|e| format!("a shared semaphore: {e}"))?;
            match self.semaphore_fd.get_semaphore_fd(
                &vk::SemaphoreGetFdInfoKHR::default().semaphore(made).handle_type(opaque),
            ) {
                Ok(fd) => Ok((made, OwnedFd::from_raw_fd(fd))),
                Err(e) => {
                    self.device.destroy_semaphore(made, None);
                    Err(format!("exporting a semaphore: {e}"))
                }
            }
        }
    }
}

/// A buffer of ours and its memory.
struct Buffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    /// Its size, in bytes.
    size: u64,
    /// Its memory's.
    #[cfg_attr(not(unix), allow(dead_code))]
    allocation: u64,
    /// The host's view of the memory (null: not mapped).
    map: *mut u8,
    /// Whether the mapping needs no invalidation.
    coherent: bool,
}

impl Buffer {
    /// Destroys it.
    ///
    /// # Safety
    /// It is `ctx`'s, and no work of the GPU that uses it is pending.
    unsafe fn destroy(self, ctx: &Vk) {
        // SAFETY: the caller's.
        unsafe {
            ctx.device.destroy_buffer(self.buffer, None);
            ctx.device.free_memory(self.memory, None);
        }
    }

    /// The first `len` bytes, as the GPU wrote them.
    ///
    /// # Safety
    /// The buffer is mapped, `len <= size`, and the GPU's writes are done
    /// (their fence was waited for).
    unsafe fn read(&self, ctx: &Vk, len: usize) -> Result<&[u8], String> {
        if !self.coherent {
            let range =
                vk::MappedMemoryRange::default().memory(self.memory).offset(0).size(vk::WHOLE_SIZE);
            // SAFETY: the memory is mapped whole.
            unsafe { ctx.device.invalidate_mapped_memory_ranges(&[range]) }
                .map_err(|e| format!("reading the picture: {e}"))?;
        }
        // SAFETY: the caller's; the mapping lives as long as `self`.
        Ok(unsafe { std::slice::from_raw_parts(self.map, len) })
    }
}

/// A shared buffer's turn in the protocol of [`Shared`].
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Turn {
    /// Never handed out: no wait and no transfer before it is written.
    Fresh,
    /// Handed out last: the front end may be showing it.
    Shown,
    /// Handed out before that: the front end has signaled `released`.
    Released,
}

/// One shared buffer of ours.
#[cfg(unix)]
struct Slot {
    id: u32,
    out: Buffer,
    ready: vk::Semaphore,
    released: vk::Semaphore,
    turn: Turn,
    /// When it was last handed out (a count of pictures).
    handed: u64,
}

#[cfg(unix)]
impl Slot {
    /// # Safety
    /// As [`Buffer::destroy`], for the semaphores too.
    unsafe fn destroy(self, ctx: &Vk) {
        // SAFETY: the caller's.
        unsafe {
            self.out.destroy(ctx);
            ctx.device.destroy_semaphore(self.ready, None);
            ctx.device.destroy_semaphore(self.released, None);
        }
    }
}

/// The shared buffers, while sharing is on.
#[cfg(unix)]
#[derive(Default)]
struct SharedSet {
    slots: Vec<Slot>,
    /// Earlier sets, with how many more calls they are kept.
    retired: Vec<(Vec<Slot>, u32)>,
    /// The set's buffers, until a picture in them is handed out with them.
    unsent: Vec<SharedBuffer>,
    next_id: u32,
    handed: u64,
    last: Option<Key>,
}

/// The pixels that are one call late ([`crate::Gpu::read_picture`]).
#[derive(Default)]
struct Late {
    buffers: [Option<Buffer>; 2],
    /// The pass started by the last call: its buffer, size and ring entry.
    pending: Option<(usize, (u32, u32), usize)>,
    last: Option<Key>,
}

/// The display's gamma ramp as the pass applies it.
struct Ramp {
    /// `hle_disp_gamma`'s sequence number of it.
    seen: u32,
    rgb: [[u8; 256]; 3],
    identity: bool,
}

/// One pass in flight.
struct Work {
    commands: vk::CommandBuffer,
    fence: vk::Fence,
    set: vk::DescriptorSet,
    /// Submitted, and its fence not yet waited for.
    busy: bool,
}

/// What follows the pass in its submission.
enum After {
    /// The host reads the buffer after the fence.
    Host,
    /// A shared buffer: `released` waited on first (and the buffer taken from
    /// the external family) when it was handed out before, and `ready`
    /// signaled after it is given back.
    #[cfg(unix)]
    Shared { released: Option<vk::Semaphore>, ready: vk::Semaphore },
}

/// A front frame that is ours until it is dropped: the slot held and the
/// display images kept (`hle_disp_use_begin`).
struct Held(HleDispFrame);

impl Drop for Held {
    fn drop(&mut self) {
        // SAFETY: the slot was acquired inside `hle_disp_use_begin`, and the
        // work that reads it, if any, is submitted.
        unsafe {
            ffi::hle_disp_release(self.0.slot);
            ffi::hle_disp_use_end();
        }
    }
}

/// Everything of the pass: the pipeline, its ring, the outputs.
struct Pass {
    vk: Vk,
    sampler: vk::Sampler,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptors: vk::DescriptorPool,
    pool: vk::CommandPool,
    ring: Vec<Work>,
    next: usize,
    /// `RING` shares of `RAMP_BYTES`, host-coherent.
    ramps: Buffer,
    ramp: Ramp,
    #[cfg(unix)]
    set: Option<SharedSet>,
    /// The number of the next shared buffer, kept while sharing is off.
    #[cfg(unix)]
    next_id: u32,
    late: Late,
    /// [`crate::Gpu::read_picture_now`]'s.
    now: Option<Buffer>,
}

// SAFETY: the raw pointers are mappings of memory the pass owns, used only
// under `State::pass`'s lock; the Vulkan handles are plain values, and the
// queue is used only under the renderer's queue lock.
unsafe impl Send for Pass {}

impl Pass {
    fn new() -> Result<Pass, String> {
        let ctx = Vk::new()?;
        let words = compile(SHADER)?;
        let d = &ctx.device;
        // SAFETY: every structure is complete and lives until its call
        // returns. What is made before a failure is left to the process (one
        // failure at most: the error goes to the caller, who stops asking).
        unsafe {
            let sampler = d
                .create_sampler(
                    &vk::SamplerCreateInfo::default()
                        .mag_filter(vk::Filter::LINEAR)
                        .min_filter(vk::Filter::LINEAR)
                        .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                        .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                        .max_lod(0.0),
                    None,
                )
                .map_err(|e| format!("a sampler: {e}"))?;
            let binding = |n: u32, kind: vk::DescriptorType| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(n)
                    .descriptor_type(kind)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            };
            let bindings = [
                binding(0, vk::DescriptorType::COMBINED_IMAGE_SAMPLER),
                binding(1, vk::DescriptorType::STORAGE_BUFFER),
                binding(2, vk::DescriptorType::STORAGE_BUFFER),
            ];
            let set_layout = d
                .create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
                    None,
                )
                .map_err(|e| format!("a descriptor set layout: {e}"))?;
            let push = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .size(16)];
            let layouts = [set_layout];
            let layout = d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default()
                        .set_layouts(&layouts)
                        .push_constant_ranges(&push),
                    None,
                )
                .map_err(|e| format!("a pipeline layout: {e}"))?;
            let module = d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .map_err(|e| format!("the pass's shader: {e}"))?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let made = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                None,
            );
            d.destroy_shader_module(module, None);
            let pipeline = made.map_err(|(_, e)| format!("the pass's pipeline: {e}"))?[0];
            let sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .descriptor_count(RING as u32),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(2 * RING as u32),
            ];
            let descriptors = d
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(RING as u32)
                        .pool_sizes(&sizes),
                    None,
                )
                .map_err(|e| format!("a descriptor pool: {e}"))?;
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(ctx.family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .map_err(|e| format!("a command pool: {e}"))?;
            let all_layouts = [set_layout; RING];
            let sets = d
                .allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(descriptors)
                        .set_layouts(&all_layouts),
                )
                .map_err(|e| format!("descriptor sets: {e}"))?;
            let commands = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(RING as u32),
                )
                .map_err(|e| format!("command buffers: {e}"))?;
            let mut ring = Vec::with_capacity(RING);
            for (commands, set) in commands.into_iter().zip(sets) {
                let fence = d
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| format!("a fence: {e}"))?;
                ring.push(Work { commands, fence, set, busy: false });
            }
            let ramps = ctx.host_buffer(
                RAMP_BYTES * RING as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                false,
            )?;
            Ok(Pass {
                sampler,
                set_layout,
                layout,
                pipeline,
                descriptors,
                pool,
                ring,
                next: 0,
                ramps,
                ramp: Ramp { seen: 0, rgb: identity_ramp(), identity: true },
                #[cfg(unix)]
                set: None,
                #[cfg(unix)]
                next_id: 0,
                late: Late::default(),
                now: None,
                vk: ctx,
            })
        }
    }

    /// Takes the display's gamma ramp when it changed.
    fn follow_ramp(&mut self) {
        let mut rgb = [[0u8; 256]; 3];
        let mut identity = true;
        let mut seen = self.ramp.seen;
        // SAFETY: `rgb` is the `uint8_t[3][256]` the function fills; the
        // other two are valid for writes.
        if unsafe { ffi::hle_disp_gamma(rgb.as_mut_ptr(), &mut identity, &mut seen) } {
            self.ramp = Ramp { seen, rgb, identity };
        }
    }

    /// The front frame when it is new to `last`; with `wait`, one that is
    /// front before its writes were submitted is waited for (up to a second).
    fn take(&self, last: Option<Key>, fxaa: bool, wait: bool) -> Option<(Held, Key)> {
        let deadline = Instant::now() + Duration::from_secs(1);
        loop {
            let mut f = HleDispFrame::default();
            // SAFETY: the display exists (the back end runs: the callers'
            // check), and `f` is valid for a write. A frame acquired is
            // released by `Held`.
            let held = unsafe {
                ffi::hle_disp_use_begin();
                if !ffi::hle_disp_acquire(&mut f) {
                    ffi::hle_disp_use_end();
                    return None;
                }
                Held(f)
            };
            let key = Key { display: f.r#gen, value: f.value, fxaa, ramp: self.ramp.seen };
            if last == Some(key) {
                return None;
            }
            // SAFETY: a plain getter.
            if f.value <= unsafe { ffi::hle_tl_submitted() } {
                return Some((held, key));
            }
            drop(held);
            if !wait || Instant::now() >= deadline {
                return None;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Waits for a ring entry's pass, if it is in flight.
    fn finish(&mut self, index: usize) -> Result<(), String> {
        let work = &mut self.ring[index];
        if !work.busy {
            return Ok(());
        }
        let d = &self.vk.device;
        // SAFETY: the fence is ours and was submitted with the pass.
        unsafe {
            d.wait_for_fences(&[work.fence], true, FENCE_NS)
                .map_err(|e| format!("waiting for the picture's pass: {e}"))?;
            d.reset_fences(&[work.fence]).map_err(|e| format!("a fence: {e}"))?;
        }
        work.busy = false;
        Ok(())
    }

    /// Waits for every pass in flight.
    fn idle(&mut self) -> Result<(), String> {
        (0..RING).try_for_each(|i| self.finish(i))
    }

    /// Records and submits the pass over `frame` into `out` (rows `stride`
    /// bytes apart), followed by `after`. Returns the ring entry, whose fence
    /// says when it is done.
    fn dispatch(
        &mut self,
        frame: &HleDispFrame,
        key: Key,
        out: vk::Buffer,
        stride: u32,
        after: &After,
    ) -> Result<usize, String> {
        // SAFETY: a plain getter.
        if unsafe { ffi::hle_vk_lost() } {
            return Err("the GPU's device was lost".into());
        }
        let index = self.next;
        self.next = (index + 1) % RING;
        self.finish(index)?;
        let ramp_at = index as u64 * RAMP_BYTES;
        let ramped = !self.ramp.identity;
        if ramped {
            // SAFETY: the ramp buffer is mapped, coherent, and holds RING
            // shares; this share's last pass is done (`finish`).
            unsafe {
                let to = self.ramps.map.add(ramp_at as usize);
                for (i, channel) in self.ramp.rgb.iter().enumerate() {
                    std::ptr::copy_nonoverlapping(channel.as_ptr(), to.add(i * 256), 256);
                }
            }
        }
        let (w, h) = (frame.w, frame.h);
        let work = &self.ring[index];
        let d = &self.vk.device;
        let image = [vk::DescriptorImageInfo::default()
            .sampler(self.sampler)
            .image_view(vk::ImageView::from_raw(frame.view))
            .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)];
        let ramp = [vk::DescriptorBufferInfo::default()
            .buffer(self.ramps.buffer)
            .offset(ramp_at)
            .range(768)];
        let target = [vk::DescriptorBufferInfo::default()
            .buffer(out)
            .offset(0)
            .range(u64::from(stride) * u64::from(h))];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(work.set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(&image),
            vk::WriteDescriptorSet::default()
                .dst_set(work.set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&ramp),
            vk::WriteDescriptorSet::default()
                .dst_set(work.set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&target),
        ];
        let flags = u32::from(key.fxaa) | u32::from(ramped) << 1;
        let mut push = [0u8; 16];
        for (i, v) in [w, h, stride / 4, flags].into_iter().enumerate() {
            push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let cb = work.commands;
        let compute = vk::PipelineStageFlags::COMPUTE_SHADER;
        let barrier = |from: u32, to: u32, src: vk::AccessFlags, dst: vk::AccessFlags| {
            vk::BufferMemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(from)
                .dst_queue_family_index(to)
                .buffer(out)
                .offset(0)
                .size(vk::WHOLE_SIZE)
        };
        #[cfg(unix)]
        let family = self.vk.family;
        // SAFETY: the descriptor set and command buffer are this entry's,
        // whose last pass is done; the image view is the held frame's (its
        // image stays until `Held` is dropped, after the submission), in
        // SHADER_READ_ONLY_OPTIMAL; every buffer is large enough for what is
        // written (`range`); the barriers name buffers of this device.
        unsafe {
            d.update_descriptor_sets(&writes, &[]);
            d.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty())
                .map_err(|e| format!("a command buffer: {e}"))?;
            d.begin_command_buffer(
                cb,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .map_err(|e| format!("a command buffer: {e}"))?;
            #[cfg(unix)]
            if let After::Shared { released: Some(_), .. } = after {
                let take = barrier(
                    vk::QUEUE_FAMILY_EXTERNAL,
                    family,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::SHADER_WRITE,
                );
                d.cmd_pipeline_barrier(
                    cb,
                    compute,
                    compute,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[take],
                    &[],
                );
            }
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            d.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[work.set],
                &[],
            );
            d.cmd_push_constants(cb, self.layout, vk::ShaderStageFlags::COMPUTE, 0, &push);
            d.cmd_dispatch(cb, w.div_ceil(8), h.div_ceil(8), 1);
            let (give, stage) = match after {
                After::Host => (
                    barrier(
                        vk::QUEUE_FAMILY_IGNORED,
                        vk::QUEUE_FAMILY_IGNORED,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::HOST_READ,
                    ),
                    vk::PipelineStageFlags::HOST,
                ),
                #[cfg(unix)]
                After::Shared { .. } => (
                    barrier(
                        family,
                        vk::QUEUE_FAMILY_EXTERNAL,
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::empty(),
                    ),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                ),
            };
            d.cmd_pipeline_barrier(
                cb,
                compute,
                stage,
                vk::DependencyFlags::empty(),
                &[],
                &[give],
                &[],
            );
            d.end_command_buffer(cb).map_err(|e| format!("a command buffer: {e}"))?;
        }
        let (waits, signals): (Vec<vk::Semaphore>, Vec<vk::Semaphore>) = match after {
            After::Host => (Vec::new(), Vec::new()),
            #[cfg(unix)]
            After::Shared { released, ready } => (released.iter().copied().collect(), vec![*ready]),
        };
        let stages = vec![compute; waits.len()];
        let list = [cb];
        let info = vk::SubmitInfo::default()
            .command_buffers(&list)
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signals);
        // SAFETY: the renderer's queue, under its lock; the command buffer is
        // complete, the fence unsignaled, and the semaphores follow the
        // protocol of `Shared` (a `released` waited on once for each signal).
        let submitted = unsafe {
            ffi::hle_vk_queue_lock();
            let r = d.queue_submit(self.vk.queue, &[info], work.fence);
            ffi::hle_vk_queue_unlock();
            r
        };
        submitted.map_err(|e| format!("submitting the picture's pass: {e}"))?;
        self.ring[index].busy = true;
        Ok(index)
    }

    /// Destroys everything but the device's own objects, once the GPU is done
    /// with it.
    fn destroy(mut self) {
        let _ = self.idle();
        #[cfg(unix)]
        if let Some(set) = self.set.take() {
            set.destroy(&self.vk);
        }
        let ctx = &self.vk;
        // SAFETY: no pass is in flight (`idle`; on a timeout the device is
        // lost, where destroying is allowed), and everything is ours.
        unsafe {
            for b in self.late.buffers.iter_mut().filter_map(Option::take).chain(self.now.take()) {
                b.destroy(ctx);
            }
            let d = &ctx.device;
            for w in &self.ring {
                d.destroy_fence(w.fence, None);
            }
            d.destroy_command_pool(self.pool, None);
            d.destroy_descriptor_pool(self.descriptors, None);
            d.destroy_pipeline(self.pipeline, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_set_layout(self.set_layout, None);
            d.destroy_sampler(self.sampler, None);
            self.ramps.destroy(ctx);
        }
    }
}

#[cfg(unix)]
impl SharedSet {
    /// Destroys every buffer, once the GPU is done with them (the caller
    /// waited).
    fn destroy(self, ctx: &Vk) {
        for slot in self.slots.into_iter().chain(self.retired.into_iter().flat_map(|(s, _)| s)) {
            // SAFETY: no pass is in flight (the caller's), and the front end
            // stopped using them (the protocol).
            unsafe { slot.destroy(ctx) };
        }
    }

    /// A set whose buffers hold `bytes`, made when the one there is smaller.
    fn fit(&mut self, ctx: &Vk, bytes: u64) -> Result<(), String> {
        if self.slots.len() == BUFFERS && self.slots[0].out.size >= bytes {
            return Ok(());
        }
        let mut slots = Vec::with_capacity(BUFFERS);
        let mut buffers = Vec::with_capacity(BUFFERS);
        let made = (0..BUFFERS).try_for_each(|_| {
            let (out, memory) = ctx.exported_buffer(bytes)?;
            let ((ready, ready_fd), (released, released_fd)) =
                match (ctx.exported_semaphore(), ctx.exported_semaphore()) {
                    (Ok(ready), Ok(released)) => (ready, released),
                    (ready, released) => {
                        let why = [&ready, &released]
                            .into_iter()
                            .find_map(|r| r.as_ref().err().cloned())
                            .unwrap_or_default();
                        // SAFETY: nothing used them yet.
                        unsafe {
                            out.destroy(ctx);
                            for (s, _) in [ready, released].into_iter().flatten() {
                                ctx.device.destroy_semaphore(s, None);
                            }
                        }
                        return Err(why);
                    }
                };
            let id = self.next_id;
            self.next_id = self.next_id.wrapping_add(1);
            buffers.push(SharedBuffer {
                id,
                memory,
                allocation: out.allocation,
                size: out.size,
                dedicated: true,
                ready: ready_fd,
                released: released_fd,
            });
            slots.push(Slot { id, out, ready, released, turn: Turn::Fresh, handed: 0 });
            Ok(())
        });
        if let Err(e) = made {
            for slot in slots {
                // SAFETY: nothing used them.
                unsafe { slot.destroy(ctx) };
            }
            return Err(e);
        }
        // The front end shows a picture of the old set until it gets the
        // new one: the old one is kept one call longer.
        let old = std::mem::replace(&mut self.slots, slots);
        if !old.is_empty() {
            self.retired.push((old, 2));
        }
        self.unsent = buffers;
        Ok(())
    }

    /// The buffer to write next: one never handed out, else the one given
    /// back longest ago.
    fn pick(&self) -> Option<usize> {
        let fresh = self.slots.iter().position(|s| s.turn == Turn::Fresh);
        fresh.or_else(|| {
            (0..self.slots.len())
                .filter(|&i| self.slots[i].turn == Turn::Released)
                .min_by_key(|&i| self.slots[i].handed)
        })
    }

    /// Buffer `index` is handed out: the one shown before is given back.
    fn hand_out(&mut self, index: usize) {
        self.handed += 1;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if i == index {
                slot.turn = Turn::Shown;
                slot.handed = self.handed;
            } else if slot.turn == Turn::Shown {
                slot.turn = Turn::Released;
            }
        }
    }
}

/// GLSL to SPIR-V with the renderer's compiler, for its device's version.
fn compile(source: &str) -> Result<Vec<u32>, String> {
    let text = CString::new(source).map_err(|e| e.to_string())?;
    let mut n = 0usize;
    // SAFETY: `text` is NUL-terminated; the result is NULL or `n` words that
    // are ours to free with `g_free`.
    unsafe {
        let words = ffi::hle_glsl_compile(HLE_SHADER_COMPUTE, text.as_ptr(), &mut n);
        if words.is_null() {
            return Err("the pass's shader did not compile (the log has why)".into());
        }
        let out = std::slice::from_raw_parts(words, n).to_vec();
        ffi::g_free(words.cast());
        Ok(out)
    }
}

/// The ramp that changes nothing.
fn identity_ramp() -> [[u8; 256]; 3] {
    let mut rgb = [[0u8; 256]; 3];
    for channel in &mut rgb {
        for (i, v) in channel.iter_mut().enumerate() {
            *v = i as u8;
        }
    }
    rgb
}

/// Whether the renderer's display exists and nothing is shut down.
fn live(s: &ffi::Shared) -> bool {
    // SAFETY: plain getters.
    !s.closed.load(std::sync::atomic::Ordering::Acquire)
        && unsafe { ffi::hle_back_running() && ffi::hle_vk_ready() }
}

/// The pass, made at the first call that needs it.
fn pass(slot: &mut Option<Pass>) -> Result<&mut Pass, String> {
    if slot.is_none() {
        let made = Pass::new()?;
        log::debug!(
            target: "gpu",
            "pictures for the front end: {}",
            made.vk.no_share.as_deref().unwrap_or("can be shared")
        );
        *slot = Some(made);
    }
    Ok(slot.as_mut().expect("made above"))
}

/// A look for a new frame: the frame counter, and the vblank's pickups when
/// it keeps to the display's refreshes (as the presenter's looks are).
fn look(s: &ffi::Shared) {
    let now = os::monotonic_ns();
    s.present.count(now);
    if s.nv.vblank_locked() && !s.nv.vblank_timed() {
        s.nv.display_pickup(now);
    }
}

/// [`crate::Gpu::uuids`].
pub(crate) fn uuids(s: &ffi::Shared) -> Option<([u8; 16], [u8; 16])> {
    if !live(s) {
        return None;
    }
    let mut guard = lock(&s.share.pass);
    let pass = pass(&mut guard).ok()?;
    pass.vk.no_share.is_none().then_some(pass.vk.uuids)
}

/// [`crate::Gpu::share_pictures`].
#[cfg(unix)]
pub(crate) fn share_pictures(s: &ffi::Shared, on: bool) -> Result<(), String> {
    let mut guard = lock(&s.share.pass);
    if !on {
        if let Some(pass) = guard.as_mut()
            && let Some(set) = pass.set.take()
        {
            pass.next_id = set.next_id;
            pass.idle()?;
            set.destroy(&pass.vk);
        }
        return Ok(());
    }
    if !live(s) {
        return Err("the renderer is not running".into());
    }
    let pass = pass(&mut guard)?;
    if let Some(why) = &pass.vk.no_share {
        return Err(why.clone());
    }
    if pass.set.is_none() {
        pass.set = Some(SharedSet { next_id: pass.next_id, ..SharedSet::default() });
    }
    Ok(())
}

/// [`crate::Gpu::shared_picture`].
#[cfg(unix)]
pub(crate) fn shared_picture(s: &ffi::Shared) -> Result<Shared, String> {
    if !live(s) {
        return Ok(Shared::default());
    }
    let mut guard = lock(&s.share.pass);
    let Some(pass) = guard.as_mut().filter(|p| p.set.is_some()) else {
        return Err("pictures are not shared (Gpu::share_pictures)".into());
    };
    look(s);
    // Sets the front end has let go of.
    let set = pass.set.as_mut().expect("checked above");
    set.retired.iter_mut().for_each(|(_, calls)| *calls = calls.saturating_sub(1));
    if set.retired.iter().any(|(_, calls)| *calls == 0) {
        pass.idle()?;
        let set = pass.set.as_mut().expect("checked above");
        let (gone, kept) = std::mem::take(&mut set.retired).into_iter().partition(|(_, c)| *c == 0);
        set.retired = kept;
        for (slots, _) in gone {
            // SAFETY: no pass is in flight (`idle`), and the front end let go
            // of them when it got the next set.
            slots.into_iter().for_each(|slot| unsafe { slot.destroy(&pass.vk) });
        }
    }
    pass.follow_ramp();
    let last = pass.set.as_ref().and_then(|set| set.last);
    let Some((held, key)) = pass.take(last, s.present.settings.fxaa(), false) else {
        return Ok(Shared::default());
    };
    let f = held.0;
    let stride = stride(f.w);
    let set = pass.set.as_mut().expect("checked above");
    set.fit(&pass.vk, u64::from(stride) * u64::from(f.h))?;
    let index = set.pick().ok_or("no shared buffer is free")?;
    let slot = &set.slots[index];
    let (out, id, ready) = (slot.out.buffer, slot.id, slot.ready);
    let released = (slot.turn == Turn::Released).then_some(slot.released);
    pass.dispatch(&f, key, out, stride, &After::Shared { released, ready })?;
    drop(held);
    let set = pass.set.as_mut().expect("checked above");
    set.hand_out(index);
    set.last = Some(key);
    s.present.set_shown();
    Ok(Shared {
        buffers: std::mem::take(&mut set.unsent),
        picture: Some(SharedPicture { id, size: (f.w, f.h), offset: 0, stride }),
    })
}

/// [`crate::Gpu::read_picture`].
pub(crate) fn read_picture(
    s: &ffi::Shared,
    into: &mut Vec<u8>,
) -> Result<Option<(u32, u32)>, String> {
    if !live(s) {
        return Ok(None);
    }
    let mut guard = lock(&s.share.pass);
    let pass = pass(&mut guard)?;
    look(s);
    pass.follow_ramp();
    let pending = pass.late.pending.take();
    // This call's pass first, so the GPU works while the last one is copied.
    if let Some((held, key)) = pass.take(pass.late.last, s.present.settings.fxaa(), false) {
        let f = held.0;
        let index = pending.map_or(0, |(i, _, _)| 1 - i);
        let bytes = u64::from(f.w) * u64::from(f.h) * 4;
        let buffer = &mut pass.late.buffers[index];
        if buffer.as_ref().is_none_or(|b| b.size < bytes) {
            if let Some(old) = buffer.take() {
                // SAFETY: its last pass was waited for when it was read.
                unsafe { old.destroy(&pass.vk) };
            }
            *buffer = Some(pass.vk.host_buffer(bytes, OUT_USAGE, true)?);
        }
        let out = buffer.as_ref().expect("made above").buffer;
        let work = pass.dispatch(&f, key, out, f.w * 4, &After::Host)?;
        drop(held);
        pass.late.pending = Some((index, (f.w, f.h), work));
        pass.late.last = Some(key);
    }
    let Some((index, (w, h), work)) = pending else { return Ok(None) };
    pass.finish(work)?;
    let buffer = pass.late.buffers[index].as_ref().expect("written by the last call");
    // SAFETY: mapped, large enough (made for this size), and its pass is done.
    let rows = unsafe { buffer.read(&pass.vk, w as usize * h as usize * 4)? };
    into.clear();
    into.extend_from_slice(rows);
    s.present.set_shown();
    Ok(Some((w, h)))
}

/// [`crate::Gpu::read_picture_now`].
pub(crate) fn read_picture_now(
    s: &ffi::Shared,
    into: &mut Vec<u8>,
) -> Result<Option<(u32, u32)>, String> {
    if !live(s) {
        return Ok(None);
    }
    let mut guard = lock(&s.share.pass);
    let pass = pass(&mut guard)?;
    pass.follow_ramp();
    let Some((held, key)) = pass.take(None, s.present.settings.fxaa(), true) else {
        return Ok(None);
    };
    let f = held.0;
    let bytes = u64::from(f.w) * u64::from(f.h) * 4;
    if pass.now.as_ref().is_none_or(|b| b.size < bytes) {
        if let Some(old) = pass.now.take() {
            // SAFETY: its last pass was waited for below.
            unsafe { old.destroy(&pass.vk) };
        }
        pass.now = Some(pass.vk.host_buffer(bytes, OUT_USAGE, true)?);
    }
    let out = pass.now.as_ref().expect("made above").buffer;
    let work = pass.dispatch(&f, key, out, f.w * 4, &After::Host)?;
    drop(held);
    pass.finish(work)?;
    let buffer = pass.now.as_ref().expect("made above");
    // SAFETY: mapped, large enough, and its pass is done.
    let rows = unsafe { buffer.read(&pass.vk, bytes as usize)? };
    into.clear();
    into.extend_from_slice(rows);
    Ok(Some((f.w, f.h)))
}

/// Frees the pass and its buffers ([`crate::Gpu::shutdown`]).
pub(crate) fn shutdown(s: &ffi::Shared) {
    if let Some(pass) = lock(&s.share.pass).take() {
        pass.destroy();
    }
    s.share.set_waker(None);
}

#[cfg(feature = "testing")]
pub(crate) mod testing {
    //! A picture of the test's own in the renderer's display, as the render
    //! thread puts a frame there, for tests without a title.

    use super::*;

    /// The frames shown so far (their swap numbers).
    static SWAPS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

    /// See [`crate::Gpu::show_test_picture`].
    pub(crate) fn show(
        s: &ffi::Shared,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<(), String> {
        if !live(s) {
            return Err("the renderer is not running".into());
        }
        let bytes = width as usize * height as usize * 4;
        if rgba.len() != bytes {
            return Err(format!("{} bytes for {width}x{height}", rgba.len()));
        }
        let mut guard = lock(&s.share.pass);
        let pass = pass(&mut guard)?;
        let ctx = &pass.vk;
        let swap = SWAPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        // SAFETY: plain values; with no title's push buffer, nothing else
        // sizes or writes the display.
        let target = unsafe {
            if ffi::hle_disp_init(width, height) != 0 {
                return Err("the display could not be made".into());
            }
            let at = ffi::hle_disp_begin_write(swap, ffi::hle_tl_submitted());
            if at < 0 {
                return Err("no display slot is free".into());
            }
            vk::Image::from_raw(ffi::hle_disp_image(at))
        };
        let staging = ctx.host_buffer(bytes as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
        let d = &ctx.device;
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let to = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(target)
                .subresource_range(range)
        };
        // SAFETY: the staging buffer is mapped, coherent and `bytes` long; the slot's
        // image is reserved for this write; the command buffer is recorded,
        // submitted under the queue lock and waited for before anything here
        // is destroyed. The image ends in SHADER_READ_ONLY_OPTIMAL with a
        // barrier over all later commands, as the render thread's writes do.
        unsafe {
            std::ptr::copy_nonoverlapping(rgba.as_ptr(), staging.map, bytes);
            let cb = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pass.pool)
                        .command_buffer_count(1),
                )
                .map_err(|e| e.to_string())?[0];
            d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default())
                .map_err(|e| e.to_string())?;
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
            let region = vk::BufferImageCopy::default()
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1),
                )
                .image_extent(vk::Extent3D { width, height, depth: 1 });
            d.cmd_copy_buffer_to_image(
                cb,
                staging.buffer,
                target,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[region],
            );
            d.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to(
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::MEMORY_READ,
                )],
            );
            d.end_command_buffer(cb).map_err(|e| e.to_string())?;
            let fence =
                d.create_fence(&vk::FenceCreateInfo::default(), None).map_err(|e| e.to_string())?;
            let list = [cb];
            ffi::hle_vk_queue_lock();
            let r = d.queue_submit(
                ctx.queue,
                &[vk::SubmitInfo::default().command_buffers(&list)],
                fence,
            );
            ffi::hle_vk_queue_unlock();
            let r = r.and_then(|()| d.wait_for_fences(&[fence], true, FENCE_NS));
            d.destroy_fence(fence, None);
            d.free_command_buffers(pass.pool, &list);
            staging.destroy(ctx);
            r.map_err(|e| format!("the test picture's upload: {e}"))?;
            ffi::hle_disp_present(swap);
        }
        Ok(())
    }

    /// See [`crate::Gpu::test_gamma_seq`].
    pub(crate) fn gamma_seq() -> u32 {
        // SAFETY: a plain getter.
        unsafe { ffi::hle_disp_gamma_seq() }
    }
}
