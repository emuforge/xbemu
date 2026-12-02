//! A front end of the tests' own: a second Vulkan instance and device of the
//! same GPU, which imports the shared buffers and semaphores and copies each
//! picture to the host, doing what forge-app's OpenGL does by the protocol of
//! `xb_gpu::Shared`.

use std::collections::HashMap;
use std::os::fd::IntoRawFd;

use ash::vk;
use xb_gpu::{SharedBuffer, SharedPicture};

/// One imported buffer.
struct Imported {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    ready: vk::Semaphore,
    released: vk::Semaphore,
    size: u64,
}

/// The second device and what it imported.
pub struct Importer {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    kinds: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    semaphore_fd: ash::khr::external_semaphore_fd::Device,
    buffers: HashMap<u32, Imported>,
    /// The buffer it shows, which it gives back when it shows anything else.
    shown: Option<u32>,
}

/// A memory type of `bits` with `want`.
fn kind(
    kinds: &vk::PhysicalDeviceMemoryProperties,
    bits: u32,
    want: vk::MemoryPropertyFlags,
) -> u32 {
    (0..kinds.memory_type_count)
        .find(|&i| {
            bits >> i & 1 == 1 && kinds.memory_types[i as usize].property_flags.contains(want)
        })
        .expect("a memory type")
}

impl Importer {
    /// A device of the GPU with these UUIDs, in an instance of its own.
    pub fn new(uuids: ([u8; 16], [u8; 16])) -> Importer {
        // SAFETY: loads the system's Vulkan loader, kept until the importer
        // is dropped.
        let entry = unsafe { ash::Entry::load() }.expect("the Vulkan loader");
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        // SAFETY: the structure lives until the call returns.
        let instance = unsafe {
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)
        }
        .expect("an instance");
        // SAFETY: the instance is valid, and so are its physical devices; the
        // linked structure is Vulkan 1.1's.
        let physical = unsafe { instance.enumerate_physical_devices() }
            .expect("the devices")
            .into_iter()
            .find(|&p| {
                let mut ids = vk::PhysicalDeviceIDProperties::default();
                let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut ids);
                // SAFETY: as above.
                unsafe { instance.get_physical_device_properties2(p, &mut properties) };
                (ids.device_uuid, ids.driver_uuid) == uuids
            })
            .expect("the renderer's GPU, by its UUIDs");
        // SAFETY: the physical device is the instance's.
        let (family, kinds) = unsafe {
            let families = instance.get_physical_device_queue_family_properties(physical);
            let family = families
                .iter()
                .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                .expect("a queue that can copy") as u32;
            (family, instance.get_physical_device_memory_properties(physical))
        };
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let names = [
            ash::khr::external_memory_fd::NAME.as_ptr(),
            ash::khr::external_semaphore_fd::NAME.as_ptr(),
        ];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&names);
        // SAFETY: the renderer's device of the same UUIDs exported with both
        // extensions; `info` lives until the call returns.
        let device = unsafe { instance.create_device(physical, &info, None) }.expect("a device");
        // SAFETY: one queue of this family was made; the pool is this device's.
        let (queue, pool) = unsafe {
            (
                device.get_device_queue(family, 0),
                device
                    .create_command_pool(
                        &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                        None,
                    )
                    .expect("a command pool"),
            )
        };
        Importer {
            semaphore_fd: ash::khr::external_semaphore_fd::Device::new(&instance, &device),
            _entry: entry,
            instance,
            device,
            queue,
            family,
            kinds,
            pool,
            buffers: HashMap::new(),
            shown: None,
        }
    }

    /// Drops every buffer it has (after its own work, without signaling)
    /// and imports these, when there are any.
    pub fn take(&mut self, buffers: Vec<SharedBuffer>) {
        if buffers.is_empty() {
            return;
        }
        // SAFETY: after the wait nothing uses the old objects. The new ones
        // are imported from descriptors exported for this GPU, with the sizes
        // and the dedicated allocation given; each descriptor belongs to the
        // device after its import.
        unsafe {
            self.device.device_wait_idle().expect("idle");
            for (_, old) in self.buffers.drain() {
                self.device.destroy_buffer(old.buffer, None);
                self.device.free_memory(old.memory, None);
                self.device.destroy_semaphore(old.ready, None);
                self.device.destroy_semaphore(old.released, None);
            }
            self.shown = None;
            let opaque = vk::ExternalMemoryHandleTypeFlags::OPAQUE_FD;
            for shared in buffers {
                assert!(shared.dedicated && shared.size <= shared.allocation);
                let mut outside =
                    vk::ExternalMemoryBufferCreateInfo::default().handle_types(opaque);
                let info = vk::BufferCreateInfo::default()
                    .size(shared.size)
                    .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                    .push_next(&mut outside);
                let buffer = self.device.create_buffer(&info, None).expect("a buffer");
                let needs = self.device.get_buffer_memory_requirements(buffer);
                let kind = kind(
                    &self.kinds,
                    needs.memory_type_bits,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                );
                let mut dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
                let mut import = vk::ImportMemoryFdInfoKHR::default()
                    .handle_type(opaque)
                    .fd(shared.memory.into_raw_fd());
                let info = vk::MemoryAllocateInfo::default()
                    .allocation_size(shared.allocation)
                    .memory_type_index(kind)
                    .push_next(&mut dedicated)
                    .push_next(&mut import);
                let memory = self.device.allocate_memory(&info, None).expect("the import");
                self.device.bind_buffer_memory(buffer, memory, 0).expect("binding");
                let semaphore = |fd: std::os::fd::OwnedFd| {
                    let made = self
                        .device
                        .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                        .expect("a semaphore");
                    let info = vk::ImportSemaphoreFdInfoKHR::default()
                        .semaphore(made)
                        .handle_type(vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD)
                        .fd(fd.into_raw_fd());
                    self.semaphore_fd.import_semaphore_fd(&info).expect("a semaphore's import");
                    made
                };
                let ready = semaphore(shared.ready);
                let released = semaphore(shared.released);
                self.buffers.insert(
                    shared.id,
                    Imported { buffer, memory, ready, released, size: shared.size },
                );
            }
        }
    }

    /// A one-time command buffer, recording.
    fn commands(&self) -> vk::CommandBuffer {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
            .command_buffer_count(1);
        // SAFETY: the pool is this device's, used by this thread alone.
        unsafe {
            let commands = self.device.allocate_command_buffers(&info).expect("commands")[0];
            self.device
                .begin_command_buffer(commands, &vk::CommandBufferBeginInfo::default())
                .expect("recording");
            commands
        }
    }

    /// Takes `buffer` from the external family (`acquire`) or gives it back.
    fn ownership(&self, commands: vk::CommandBuffer, buffer: vk::Buffer, acquire: bool) {
        let (from, to, src, dst) = if acquire {
            (
                vk::QUEUE_FAMILY_EXTERNAL,
                self.family,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_READ,
            )
        } else {
            (
                self.family,
                vk::QUEUE_FAMILY_EXTERNAL,
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::empty(),
            )
        };
        let barrier = [vk::BufferMemoryBarrier::default()
            .src_access_mask(src)
            .dst_access_mask(dst)
            .src_queue_family_index(from)
            .dst_queue_family_index(to)
            .buffer(buffer)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let transfer = vk::PipelineStageFlags::TRANSFER;
        let second = if acquire { transfer } else { vk::PipelineStageFlags::BOTTOM_OF_PIPE };
        // SAFETY: the command buffer is recording; the buffer is this
        // device's.
        unsafe {
            self.device.cmd_pipeline_barrier(
                commands,
                transfer,
                second,
                vk::DependencyFlags::empty(),
                &[],
                &barrier,
                &[],
            );
        }
    }

    /// Ends and submits `commands` (if any) with the waits and signals, and
    /// waits for it.
    fn submit(
        &self,
        commands: Option<vk::CommandBuffer>,
        wait: Option<vk::Semaphore>,
        signal: Option<vk::Semaphore>,
    ) {
        let list: Vec<_> = commands.into_iter().collect();
        let waits: Vec<_> = wait.into_iter().collect();
        let stages = vec![vk::PipelineStageFlags::TRANSFER; waits.len()];
        let signals: Vec<_> = signal.into_iter().collect();
        let info = [vk::SubmitInfo::default()
            .command_buffers(&list)
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&stages)
            .signal_semaphores(&signals)];
        // SAFETY: the command buffers are complete; the semaphores follow the
        // protocol (`ready` once for each picture, `released` once after it);
        // the fence is new, waited for and destroyed here.
        unsafe {
            for c in &list {
                self.device.end_command_buffer(*c).expect("recorded");
            }
            let fence =
                self.device.create_fence(&vk::FenceCreateInfo::default(), None).expect("a fence");
            self.device.queue_submit(self.queue, &info, fence).expect("submitted");
            self.device.wait_for_fences(&[fence], true, 5_000_000_000).expect("done");
            self.device.destroy_fence(fence, None);
            if !list.is_empty() {
                self.device.free_command_buffers(self.pool, &list);
            }
        }
    }

    /// Shows `picture`: gives back the buffer shown before (`released`
    /// once), waits on `ready`, takes the buffer, copies the rows to the
    /// host and gives the buffer back to the external family. `None` keeps
    /// what is shown, as forge-app does for "the same as before".
    pub fn show(&mut self, picture: Option<&SharedPicture>) -> Option<Vec<u8>> {
        let picture = picture?;
        self.give_back();
        let imported = &self.buffers[&picture.id];
        let (buffer, ready) = (imported.buffer, imported.ready);
        let (w, h) = picture.size;
        let bytes = u64::from(picture.stride) * u64::from(h);
        assert!(picture.offset % 4 == 0 && picture.stride % 4 == 0 && picture.stride >= w * 4);
        assert!(picture.offset + bytes <= imported.size, "the picture is inside its buffer");
        // SAFETY: the host buffer is new, `bytes` long, mapped after the copy
        // is done and destroyed here.
        unsafe {
            let d = &self.device;
            let info = vk::BufferCreateInfo::default()
                .size(bytes)
                .usage(vk::BufferUsageFlags::TRANSFER_DST);
            let host = d.create_buffer(&info, None).expect("a host buffer");
            let needs = d.get_buffer_memory_requirements(host);
            let k = kind(
                &self.kinds,
                needs.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            );
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(needs.size)
                        .memory_type_index(k),
                    None,
                )
                .expect("host memory");
            d.bind_buffer_memory(host, memory, 0).expect("binding");
            let commands = self.commands();
            self.ownership(commands, buffer, true);
            let region = [vk::BufferCopy::default().src_offset(picture.offset).size(bytes)];
            d.cmd_copy_buffer(commands, buffer, host, &region);
            self.ownership(commands, buffer, false);
            let host_barrier = [vk::BufferMemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .buffer(host)
                .size(vk::WHOLE_SIZE)];
            d.cmd_pipeline_barrier(
                commands,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[],
                &host_barrier,
                &[],
            );
            self.submit(Some(commands), Some(ready), None);
            let map = d
                .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                .expect("mapped");
            let all = std::slice::from_raw_parts(map.cast::<u8>(), bytes as usize);
            let mut out = Vec::with_capacity((w * h * 4) as usize);
            for row in all.chunks(picture.stride as usize) {
                out.extend_from_slice(&row[..w as usize * 4]);
            }
            d.unmap_memory(memory);
            d.destroy_buffer(host, None);
            d.free_memory(memory, None);
            self.shown = Some(picture.id);
            Some(out)
        }
    }

    /// Gives back the buffer shown: one signal of `released`.
    fn give_back(&mut self) {
        if let Some(id) = self.shown.take() {
            let released = self.buffers[&id].released;
            self.submit(None, None, Some(released));
        }
    }

    /// Stops using every buffer, as before sharing is turned off: what it
    /// shows is given back and its work is done.
    pub fn stop(&mut self) {
        self.give_back();
        // SAFETY: a wait.
        unsafe { self.device.device_wait_idle() }.expect("idle");
    }
}

impl Drop for Importer {
    fn drop(&mut self) {
        // SAFETY: after the wait nothing of this device runs, and everything
        // here is its own.
        unsafe {
            let _ = self.device.device_wait_idle();
            for (_, old) in self.buffers.drain() {
                self.device.destroy_buffer(old.buffer, None);
                self.device.free_memory(old.memory, None);
                self.device.destroy_semaphore(old.ready, None);
                self.device.destroy_semaphore(old.released, None);
            }
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}
