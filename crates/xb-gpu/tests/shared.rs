//! The pictures a front end takes (`Gpu::shared_picture`, `Gpu::read_picture`,
//! `Gpu::read_picture_now`), with pictures of the test's own in the display
//! (`Gpu::show_test_picture`) and a front end of the test's own (`importer`)
//! that imports the shared buffers into a second Vulkan device and reads them
//! as forge-app's OpenGL does.
//!
//! One test: a process can create one `Gpu`. It runs on the device the
//! renderer picks (`XBASED_GPU=N` picks the Nth that the loader lists). On a
//! device that cannot share (llvmpipe) it says so and checks the pixels
//! alone. Prints `SKIPPED` and passes without a usable Vulkan device.

#![cfg(unix)]

mod common;
mod importer;

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use importer::Importer;
use xb_gpu::regs::reg;
use xb_gpu::{FatalKind, Gpu, GpuConfig};
use xb_types::irq::IrqHub;
use xb_types::settings::Settings;

/// A ramp that changes every value: red falls, green bends, blue halves.
fn ramp() -> [[u8; 256]; 3] {
    let mut rgb = [[0u8; 256]; 3];
    for i in 0..256 {
        rgb[0][i] = 255 - i as u8;
        rgb[1][i] = (i * i / 255) as u8;
        rgb[2][i] = (i / 2) as u8;
    }
    rgb
}

/// The ramp that changes nothing.
fn identity() -> [[u8; 256]; 3] {
    let mut rgb = [[0u8; 256]; 3];
    for channel in &mut rgb {
        for (i, v) in channel.iter_mut().enumerate() {
            *v = i as u8;
        }
    }
    rgb
}

/// Gives the console's DAC a gamma ramp as Direct3D does (index 0, then 768
/// bytes) and waits for the renderer to take it, when it is a new one.
fn set_ramp(gpu: &Gpu, rgb: &[[u8; 256]; 3]) {
    let before = gpu.test_gamma_seq();
    gpu.mmio_write(reg::PRMDIO_WRITE_INDEX, 1, 0);
    for i in 0..256 {
        for channel in rgb {
            gpu.mmio_write(reg::PRMDIO_DATA, 1, u32::from(channel[i]));
        }
    }
    let t0 = Instant::now();
    loop {
        let seq = gpu.test_gamma_seq();
        if seq != before && seq.is_multiple_of(2) {
            return;
        }
        assert!(t0.elapsed() < Duration::from_secs(2), "the renderer took the ramp");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// A picture of `scale` times 640x480, the same for the same scale: flat
/// diagonal stripes of two colours (edges that FXAA smooths) and a band of
/// gradients at the top (many values through the ramp).
fn pattern(scale: u32) -> (u32, u32, Vec<u8>) {
    let (w, h) = (640 * scale, 480 * scale);
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = (x / scale, y / scale);
            let px = if v < 16 {
                [(u % 256) as u8, (u * 3 % 256) as u8, (v * 16) as u8, 255]
            } else if (u * 3 + v * 2) % 97 < 40 {
                [200, 40, 90, 255]
            } else {
                [20, 180, 230, 255]
            };
            rgba.extend_from_slice(&px);
        }
    }
    (w, h, rgba)
}

/// `rgba` through `rgb`, alpha 255.
fn through(rgba: &[u8], rgb: &[[u8; 256]; 3]) -> Vec<u8> {
    rgba.chunks(4)
        .flat_map(|p| [rgb[0][p[0] as usize], rgb[1][p[1] as usize], rgb[2][p[2] as usize], 255])
        .collect()
}

/// Whether the dot at (x, y) and its eight neighbours are the same colour.
fn flat(rgba: &[u8], w: u32, h: u32, x: u32, y: u32) -> bool {
    let at = |x: u32, y: u32| &rgba[(y * w + x) as usize * 4..][..4];
    let me = at(x, y);
    (y.saturating_sub(1)..=(y + 1).min(h - 1))
        .all(|v| (x.saturating_sub(1)..=(x + 1).min(w - 1)).all(|u| at(u, v) == me))
}

#[test]
fn the_shared_pictures_and_the_pixels_are_the_frame_through_fxaa_and_the_ramp() {
    common::init_log();
    let host = Arc::new(common::MockHost::new());
    #[cfg(target_os = "android")]
    let cache = std::path::Path::new("/data/local/tmp").join("xb-gpu-shared");
    #[cfg(not(target_os = "android"))]
    let cache = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("xb-gpu-shared");
    let _ = std::fs::remove_dir_all(&cache);
    let config = GpuConfig::from_settings(&Settings { fxaa: false, ..Settings::default() }, &cache);
    // SAFETY: the mock's RAM is a leaked allocation of RAM_SIZE bytes.
    let gpu = unsafe {
        Gpu::new(host.clone(), host.ram(), common::RAM_SIZE, Arc::new(IrqHub::new()), config, None)
    }
    .expect("the first GPU of the process");
    let mut pixels = Vec::new();
    assert_eq!(gpu.read_picture_now(&mut pixels), Ok(None), "nothing before the renderer runs");
    assert_eq!(gpu.uuids(), None);
    match gpu.title_start() {
        Err(fatal) if fatal.kind == FatalKind::Driver => {
            println!("SKIPPED: no usable Vulkan device on this machine: {fatal}");
            gpu.shutdown();
            return;
        }
        Err(fatal) => panic!("the title did not start: {fatal:?}"),
        Ok(info) => assert_eq!(info.title_id, common::TITLE_ID),
    }
    assert!(host.kicks.load(Ordering::Relaxed) >= 1);
    let woken = Arc::new(AtomicU32::new(0));
    let counter = woken.clone();
    gpu.set_frame_waker(Some(Arc::new(move || {
        counter.fetch_add(1, Ordering::Relaxed);
    })));

    assert_eq!(gpu.read_picture_now(&mut pixels), Ok(None), "no frame yet");
    assert_eq!(gpu.read_picture(&mut pixels), Ok(None), "no frame yet");
    let mut importer = match gpu.uuids() {
        Some(uuids) => {
            gpu.share_pictures(true).expect("a device with UUIDs shares");
            println!("this device shares pictures: each is read by a second device too");
            Some(Importer::new(uuids))
        }
        None => {
            let why = gpu.share_pictures(true).expect_err("a device without UUIDs cannot share");
            println!("this device cannot share pictures ({why}): the pixels alone are checked");
            None
        }
    };
    if importer.is_some() {
        let nothing = gpu.shared_picture().expect("sharing is on");
        assert!(nothing.picture.is_none() && nothing.buffers.is_empty(), "no frame yet");
    }

    // (scale, FXAA, the ramp)
    let cases = [
        (1, false, false),
        (1, true, false),
        (1, true, true),
        (1, false, true),
        (2, false, false),
        (2, true, false),
        (2, true, true),
        (1, false, false),
    ];
    let (mut ramped, mut grown) = (false, 0u32);
    let mut with_fxaa: [Option<Vec<u8>>; 3] = Default::default();
    for (n, (scale, fxaa, ramp_on)) in cases.into_iter().enumerate() {
        let what = format!("case {n}: scale {scale}, FXAA {fxaa}, ramp {ramp_on}");
        let (w, h, rgba) = pattern(scale);
        let before = woken.load(Ordering::Relaxed);
        gpu.show_test_picture(w, h, &rgba).expect("the test's picture");
        assert!(woken.load(Ordering::Relaxed) > before, "{what}: a new front frame wakes");
        gpu.set_fxaa(fxaa);
        if ramp_on != ramped {
            let before = woken.load(Ordering::Relaxed);
            set_ramp(&gpu, &if ramp_on { ramp() } else { identity() });
            assert!(woken.load(Ordering::Relaxed) > before, "{what}: a new ramp wakes");
            ramped = ramp_on;
        }
        let table = if ramp_on { ramp() } else { identity() };

        // The picture now, and what it has to be.
        assert_eq!(gpu.read_picture_now(&mut pixels), Ok(Some((w, h))), "{what}");
        let now = pixels.clone();
        let plain = through(&rgba, &table);
        if fxaa {
            let changed = now.chunks(4).zip(plain.chunks(4)).filter(|(a, b)| a != b).count();
            assert!(changed > 0, "{what}: FXAA smooths the stripes' edges");
            for y in 0..h {
                for x in 0..w {
                    if flat(&rgba, w, h, x, y) {
                        let at = (y * w + x) as usize * 4;
                        assert_eq!(
                            now[at..at + 4],
                            plain[at..at + 4],
                            "{what}: FXAA keeps ({x}, {y})"
                        );
                    }
                }
            }
            // The ramp comes after FXAA, on its rounded result.
            match (&with_fxaa[scale as usize], ramp_on) {
                (Some(bare), true) => {
                    assert!(through(bare, &table) == now, "{what}: FXAA, then the ramp")
                }
                (None, false) => with_fxaa[scale as usize] = Some(now.clone()),
                _ => {}
            }
        } else {
            assert!(now == plain, "{what}: the frame through the ramp");
        }

        // The same picture, shared: read by the second device.
        if let Some(importer) = importer.as_mut() {
            let shared = gpu.shared_picture().expect("a shared picture");
            let picture = shared.picture.expect("a new frame is a new picture");
            assert_eq!(picture.size, (w, h), "{what}");
            assert_eq!(picture.stride, xb_gpu::share::stride(w));
            assert!(picture.stride % 256 == 0 && picture.stride >= w * 4);
            let fresh = match n {
                0 => true,
                _ => scale > 1 && grown == 0,
            };
            assert_eq!(
                shared.buffers.len(),
                if fresh { 3 } else { 0 },
                "{what}: new buffers only when the picture grows"
            );
            if fresh && n > 0 {
                grown += 1;
            }
            importer.take(shared.buffers);
            assert!(
                importer.show(Some(&picture)) == Some(now.clone()),
                "{what}: the shared picture"
            );
            let again = gpu.shared_picture().expect("the same as before");
            assert!(
                again.picture.is_none() && again.buffers.is_empty(),
                "{what}: the same as before"
            );
            importer.show(None);
        }

        // The same picture, exported directly as a Linux DMA-BUF (zero CPU readback),
        // exercising both the 3-slot async ring (1 call late) and unchanged detection.
        let mut dmabuf_got = None;
        match gpu.dmabuf_picture(
            true,
            |_| {},
            |frame| {
                dmabuf_got = Some((frame.id, frame.fd, frame.size, frame.stride));
                Ok(())
            },
        ) {
            Ok(first_shown) => {
                // First call submits into the ring (returns false); second call drains it.
                assert!(!first_shown, "{what}: async DMA-BUF is 1 call late");
                let second_shown = gpu
                    .dmabuf_picture(
                        true,
                        |_| {},
                        |frame| {
                            assert!(frame.id > 0, "{what}: non-zero DMA-BUF slot id");
                            assert!(frame.fd >= 0, "{what}: valid DMA-BUF fd");
                            assert_eq!(frame.size, (w, h), "{what}: DMA-BUF size");
                            assert_eq!(
                                frame.stride,
                                xb_gpu::share::stride(w),
                                "{what}: DMA-BUF stride"
                            );
                            dmabuf_got = Some((frame.id, frame.fd, frame.size, frame.stride));
                            Ok(())
                        },
                    )
                    .expect("drain pending DMA-BUF");
                assert!(second_shown, "{what}: second call should drain pending DMA-BUF");
                assert!(dmabuf_got.is_some());
                assert!(
                    !gpu.dmabuf_picture(true, |_| {}, |_| Ok(())).expect("unchanged DMA-BUF"),
                    "{what}: same frame should report unchanged"
                );
            }
            Err(why) => {
                println!("DMA-BUF export skipped on this device: {why}");
            }
        }

        // Android AHardwareBuffer zero-copy export: verifies real AHB allocation,
        // compute imageStore pass, SYNC_FD fence export, unchanged detection, and give_back.
        #[cfg(target_os = "android")]
        match gpu.ahb_picture() {
            Ok(Some(pic)) => {
                assert_eq!(pic.size, (w, h), "{what}: AHB size");
                println!(
                    "AHB export succeeded for {what} ({}x{}, ready_fd={})",
                    pic.size.0,
                    pic.size.1,
                    pic.ready.is_some()
                );
                (pic.give_back)(None);
                assert!(
                    gpu.ahb_picture().expect("unchanged AHB").is_none(),
                    "{what}: same frame should report unchanged"
                );
            }
            Ok(None) => panic!("{what}: new frame should export an AHardwareBuffer"),
            Err(why) => {
                println!("AHardwareBuffer export skipped on this device: {why}");
            }
        }

        // The pixels, one call late.
        assert_eq!(
            gpu.read_picture(&mut pixels),
            Ok(None),
            "{what}: started, given at the next call"
        );
        assert_eq!(gpu.read_picture(&mut pixels), Ok(Some((w, h))), "{what}");
        assert!(pixels == now, "{what}: the late pixels");
        assert_eq!(gpu.read_picture(&mut pixels), Ok(None), "{what}: the same as before");
    }
    assert!(gpu.presenter().shown());

    // The same frame with another FXAA setting, then another ramp, is a new
    // picture each time.
    if let Some(importer) = importer.as_mut() {
        for change in 0..2 {
            if change == 0 {
                gpu.set_fxaa(true);
            } else {
                set_ramp(&gpu, &ramp());
            }
            assert!(gpu.read_picture_now(&mut pixels).expect("pixels").is_some());
            let shared = gpu.shared_picture().expect("a shared picture");
            assert!(shared.buffers.is_empty());
            let picture = shared.picture.expect("another setting makes another picture");
            assert!(importer.show(Some(&picture)) == Some(pixels.clone()), "change {change}");
            assert!(gpu.shared_picture().expect("nothing new").picture.is_none());
        }
        importer.stop();
        gpu.share_pictures(false).expect("sharing off");
        assert!(gpu.shared_picture().is_err(), "sharing is off");
        println!("the shared pictures were the pixels in every case");
    }
    gpu.set_frame_waker(None);
    gpu.shutdown();
    assert_eq!(gpu.read_picture(&mut pixels), Ok(None), "nothing after the shutdown");
}
