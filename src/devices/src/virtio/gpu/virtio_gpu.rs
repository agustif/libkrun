use std::collections::BTreeMap;
#[cfg(target_os = "macos")]
use std::collections::HashSet;
use std::env;
use std::io::IoSliceMut;
use std::slice;
#[cfg(target_os = "linux")]
use std::os::fd::AsRawFd;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use super::super::Queue as VirtQueue;
use super::protocol::GpuResponse::*;
use super::protocol::{
    GpuResponse, GpuResponsePlaneInfo, VirtioGpuResult, VIRTIO_GPU_BLOB_FLAG_CREATE_GUEST_HANDLE,
    VIRTIO_GPU_BLOB_MEM_HOST3D, VIRTIO_GPU_MAX_SCANOUTS,
};
#[cfg(target_os = "macos")]
use crossbeam_channel::{unbounded, Sender};
use krun_display::{
    DisplayBackend, DisplayBackendBasicFramebuffer, DisplayBackendInstance, Rect, ResourceFormat,
};
use libc::c_void;

#[cfg(all(feature = "virgl_resource_map2", target_os = "linux"))]
use rutabaga_gfx::RUTABAGA_MEM_HANDLE_TYPE_DMABUF;
#[cfg(all(not(feature = "virgl_resource_map2"), target_os = "linux"))]
use rutabaga_gfx::RUTABAGA_MEM_HANDLE_TYPE_OPAQUE_FD;
#[cfg(all(feature = "virgl_resource_map2", target_os = "linux"))]
use rutabaga_gfx::RUTABAGA_MEM_HANDLE_TYPE_SHM;
use rutabaga_gfx::{
    ResourceCreate3D, ResourceCreateBlob, Rutabaga, RutabagaBuilder, RutabagaChannel,
    RutabagaDescriptor, RutabagaFence, RutabagaFenceHandler, RutabagaIovec, Transfer3D,
    RUTABAGA_CHANNEL_TYPE_WAYLAND, RUTABAGA_MAP_CACHE_MASK,
};
#[cfg(target_os = "linux")]
use rutabaga_gfx::{
    RutabagaFromRawDescriptor, RUTABAGA_CHANNEL_TYPE_PW, RUTABAGA_CHANNEL_TYPE_X11,
    RUTABAGA_MAP_ACCESS_MASK, RUTABAGA_MAP_ACCESS_READ, RUTABAGA_MAP_ACCESS_RW,
    RUTABAGA_MAP_ACCESS_WRITE,
};
#[cfg(target_os = "macos")]
use utils::worker_message::WorkerMessage;
use vm_memory::{GuestAddress, GuestMemory, GuestMemoryMmap, VolatileSlice};

use super::{GpuError, Result};
use crate::virtio::display::DisplayInfo;
use crate::virtio::fs::ExportTable;
use crate::virtio::gpu::protocol::VIRTIO_GPU_FLAG_INFO_RING_IDX;
use crate::virtio::{InterruptTransport, VirtioShmRegion};

fn sglist_to_rutabaga_iovecs(
    vecs: &[(GuestAddress, usize)],
    mem: &GuestMemoryMmap,
) -> Result<Vec<RutabagaIovec>> {
    if vecs
        .iter()
        .any(|&(addr, len)| mem.get_slice(addr, len).is_err())
    {
        return Err(GpuError::GuestMemory);
    }

    let mut rutabaga_iovecs: Vec<RutabagaIovec> = Vec::new();
    for &(addr, len) in vecs {
        let slice = mem.get_slice(addr, len).unwrap();
        rutabaga_iovecs.push(RutabagaIovec {
            base: slice.ptr_guard_mut().as_ptr() as *mut c_void,
            len,
        });
    }
    Ok(rutabaga_iovecs)
}

/// Copy a linear 4bpp guest backing image into a packed scanout buffer.
///
/// VirglRenderer with `VIRGLRENDERER_NO_VIRGL` (macOS Venus) does not implement
/// `transfer_read` for 2D dumb/shadow buffers. Weston pixman still attaches
/// those buffers as guest iovecs, so scanout can blit them directly.
fn copy_linear_iovecs_to_packed(
    iovecs: &[RutabagaIovec],
    resource_width: u32,
    resource_height: u32,
    dest_width: u32,
    dest_height: u32,
    dest: &mut [u8],
    src_stride: u32,
    src_offset: u32,
) -> bool {
    let bpp = ResourceFormat::BYTES_PER_PIXEL;
    let width = dest_width as usize;
    let height = dest_height as usize;
    let resource_w = resource_width as usize;
    let resource_h = resource_height as usize;
    if width == 0 || height == 0 || width > resource_w || height > resource_h {
        return false;
    }
    let packed_stride = width.checked_mul(bpp).unwrap_or(0);
    let needed = packed_stride.checked_mul(height).unwrap_or(0);
    if packed_stride == 0 || dest.len() < needed {
        return false;
    }

    let total: usize = iovecs.iter().map(|iov| iov.len).sum();
    if total == 0 || iovecs.iter().any(|iov| iov.base.is_null()) {
        return false;
    }
    let min_stride = resource_w.saturating_mul(bpp);
    // virtio-gpu 2D dumb buffers are packed at width*bpp. Guest kernels page-align
    // the backing allocation, so total/height is typically packed_stride+1 and
    // treating that as a row pitch shears the scanout (~0.25px/row on 4K pages).
    // SET_SCANOUT_BLOB may also pass that padded pitch, or a too-small pitch that
    // shears the other way. Honor a real padded stride only when the extra bytes
    // cannot be explained by a single page of tail padding.
    let src_stride = effective_scanout_stride(src_stride, min_stride, height, total);
    let src_offset = src_offset as usize;

    let mut src = Vec::with_capacity(total);
    for iov in iovecs {
        // SAFETY: iovecs are guest RAM mappings that remain valid for the VM lifetime.
        let bytes = unsafe { slice::from_raw_parts(iov.base as *const u8, iov.len) };
        src.extend_from_slice(bytes);
    }
    if src_offset >= src.len() {
        return false;
    }
    let src = &src[src_offset..];

    for y in 0..height {
        let src_off = y
            .checked_mul(src_stride)
            .and_then(|off| off.checked_add(packed_stride));
        let dst_off = y.checked_mul(packed_stride);
        let Some(src_end) = src_off else {
            return false;
        };
        let Some(dst_off) = dst_off else {
            return false;
        };
        let src_start = src_end - packed_stride;
        if src_end > src.len() || dst_off + packed_stride > dest.len() {
            return false;
        }
        dest[dst_off..dst_off + packed_stride].copy_from_slice(&src[src_start..src_end]);
    }
    true
}

/// DRM fourcc packed 32-bit formats. Linux virtio-gpu SET_SCANOUT_BLOB may
/// send these instead of VIRTIO_GPU_FORMAT_* values.
const DRM_FORMAT_ARGB8888: u32 = 0x3432_5241; // 'AR24'
const DRM_FORMAT_XRGB8888: u32 = 0x3432_5258; // 'XR24'
const DRM_FORMAT_ABGR8888: u32 = 0x3432_4241; // 'AB24'
const DRM_FORMAT_XBGR8888: u32 = 0x3432_4258; // 'XB24'
const DRM_FORMAT_RGBA8888: u32 = 0x3432_4152; // 'RA24'
const DRM_FORMAT_RGBX8888: u32 = 0x3432_5852; // 'RX24'
const DRM_FORMAT_BGRA8888: u32 = 0x3432_4142; // 'BA24'
const DRM_FORMAT_BGRX8888: u32 = 0x3432_5842; // 'BX24'

fn gpu_debug_enabled() -> bool {
    env::var_os("SMOLVM_GPU_DEBUG").is_some()
}

/// Last virtio-gpu command observed on this VMM. Written from the GPU worker
/// and dumped by the abort handler so a virglrenderer/HVF abort still leaves
/// evidence in gpu-debug.log and /tmp/smolvm-gpu-abort.txt.
#[cfg(target_os = "macos")]
static LAST_GPU_CMD: Mutex<Option<String>> = Mutex::new(None);

#[cfg(target_os = "macos")]
pub fn record_gpu_cmd(cmd: &str) {
    if let Ok(mut slot) = LAST_GPU_CMD.lock() {
        *slot = Some(cmd.to_string());
    }
}

#[cfg(target_os = "macos")]
extern "C" fn gpu_abort_handler(sig: i32) {
    let last = LAST_GPU_CMD
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_else(|| "unknown".to_string());
    let msg = format!("gpu abort signal={sig} last_cmd={last}\n");
    let _ = std::fs::write("/tmp/smolvm-gpu-abort.txt", &msg);
    unsafe {
        libc::write(2, msg.as_ptr() as *const libc::c_void, msg.len());
    }
    unsafe { libc::_exit(128 + sig) };
}

#[cfg(target_os = "macos")]
fn install_gpu_abort_logger() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        libc::signal(
            libc::SIGABRT,
            gpu_abort_handler as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGSEGV,
            gpu_abort_handler as *const () as libc::sighandler_t,
        );
        libc::signal(
            libc::SIGBUS,
            gpu_abort_handler as *const () as libc::sighandler_t,
        );
    });
}

/// Ask HVF to expose host `map_ptr` at `guest_addr`. Never panics: a closed
/// worker channel or HVF failure is `ErrUnspec` so the guest can recover.
#[cfg(target_os = "macos")]
fn hvf_map_blob(
    map_sender: &Sender<WorkerMessage>,
    map_ptr: u64,
    guest_addr: u64,
    size: u64,
) -> std::result::Result<(), GpuResponse> {
    if map_ptr == 0 || size == 0 {
        error!("hvf_map_blob: invalid map_ptr={map_ptr:#x} size={size}");
        return Err(ErrUnspec);
    }
    let (reply_sender, reply_receiver) = unbounded();
    if map_sender
        .send(WorkerMessage::GpuAddMapping(
            reply_sender,
            map_ptr,
            guest_addr,
            size,
        ))
        .is_err()
    {
        error!("hvf_map_blob: map_sender closed ptr={map_ptr:#x} guest={guest_addr:#x}");
        return Err(ErrUnspec);
    }
    match reply_receiver.recv() {
        Ok(true) => Ok(()),
        Ok(false) => {
            error!(
                "hvf_map_blob: HVF rejected ptr={map_ptr:#x} guest={guest_addr:#x} size={size}"
            );
            Err(ErrUnspec)
        }
        Err(_) => {
            error!("hvf_map_blob: HVF reply dropped ptr={map_ptr:#x} guest={guest_addr:#x}");
            Err(ErrUnspec)
        }
    }
}

#[cfg(target_os = "macos")]
fn hvf_unmap_blob(
    map_sender: &Sender<WorkerMessage>,
    guest_addr: u64,
    size: u64,
) -> std::result::Result<(), GpuResponse> {
    let (reply_sender, reply_receiver) = unbounded();
    if map_sender
        .send(WorkerMessage::GpuRemoveMapping(
            reply_sender,
            guest_addr,
            size,
        ))
        .is_err()
    {
        error!("hvf_unmap_blob: map_sender closed guest={guest_addr:#x}");
        return Err(ErrUnspec);
    }
    match reply_receiver.recv() {
        Ok(true) => Ok(()),
        Ok(false) => {
            error!("hvf_unmap_blob: HVF rejected guest={guest_addr:#x} size={size}");
            Err(ErrUnspec)
        }
        Err(_) => {
            error!("hvf_unmap_blob: HVF reply dropped guest={guest_addr:#x}");
            Err(ErrUnspec)
        }
    }
}

/// Mesa Venus (https://docs.mesa3d.org/drivers/venus.html): HOST_VISIBLE
/// memory is KVM_SET_USER_MEMORY_REGION of the host mapping. Guest CPU and
/// GPU share those pages. Punching holes in the 4 GiB shm BAR SIGSEGVs HVF;
/// unmap the whole BAR once, then map each blob as its own region (krunkit
/// #114: 16 KiB). Metal vkMapMemory pointers are tried first; if HVF rejects
/// them, map the original shm pages and memcpy both ways around QueueSubmit.
#[cfg(target_os = "macos")]
fn copy_blob_bytes(src: u64, dest: u64, size: u64) {
    if size == 0 || src == 0 || dest == 0 || src == dest {
        return;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(src as *const u8, dest as *mut u8, size as usize);
    }
}

#[cfg(target_os = "macos")]
fn blob_shadow_sample(ptr: u64, size: u64) -> (u64, u32) {
    if ptr == 0 || size == 0 {
        return (u64::MAX, 0);
    }
    let n = (size as usize).min(4096);
    let bytes = unsafe { std::slice::from_raw_parts(ptr as *const u8, n) };
    let mut first = u64::MAX;
    let mut nonzero = 0u32;
    for (i, b) in bytes.iter().enumerate() {
        if *b != 0 {
            nonzero += 1;
            if first == u64::MAX {
                first = i as u64;
            }
        }
    }
    (first, nonzero)
}

fn scanout_format(format: u32) -> Option<ResourceFormat> {
    ResourceFormat::try_from(format).ok().or(match format {
        DRM_FORMAT_ARGB8888 => Some(ResourceFormat::ARGB),
        DRM_FORMAT_XRGB8888 => Some(ResourceFormat::XRGB),
        DRM_FORMAT_ABGR8888 => Some(ResourceFormat::ABGR),
        DRM_FORMAT_XBGR8888 => Some(ResourceFormat::XBGR),
        DRM_FORMAT_RGBA8888 => Some(ResourceFormat::RGBA),
        DRM_FORMAT_RGBX8888 => Some(ResourceFormat::RGBX),
        DRM_FORMAT_BGRA8888 => Some(ResourceFormat::BGRA),
        DRM_FORMAT_BGRX8888 => Some(ResourceFormat::BGRX),
        _ => None,
    })
}

fn resolve_scanout_size(
    requested_w: u32,
    requested_h: u32,
    resource_w: u32,
    resource_h: u32,
    display_w: u32,
    display_h: u32,
) -> Option<(u32, u32)> {
    let mut width = if requested_w == 0 {
        resource_w
    } else {
        requested_w
    };
    let mut height = if requested_h == 0 {
        resource_h
    } else {
        requested_h
    };
    if width == 0 || height == 0 || display_w == 0 || display_h == 0 {
        return None;
    }
    if resource_w != 0 {
        width = width.min(resource_w);
    }
    if resource_h != 0 {
        height = height.min(resource_h);
    }
    width = width.min(display_w);
    height = height.min(display_h);
    if width == 0 || height == 0 {
        None
    } else {
        Some((width, height))
    }
}

fn effective_scanout_stride(
    explicit_stride: u32,
    packed_stride: usize,
    height: usize,
    backing_len: usize,
) -> usize {
    if packed_stride == 0 {
        return packed_stride;
    }
    let explicit = explicit_stride as usize;
    if explicit == packed_stride {
        return packed_stride;
    }
    let page = 4096usize;
    let packed_size = packed_stride.saturating_mul(height);
    let page_padded = packed_size.div_ceil(page).saturating_mul(page);
    let looks_like_page_tail = height > 0
        && backing_len >= packed_size
        && backing_len <= page_padded.saturating_add(page)
        && {
            let inferred = backing_len / height;
            explicit == 0
                || explicit == inferred
                || explicit == page_padded / height
                || (explicit > packed_stride && (explicit - packed_stride).saturating_mul(height) <= page)
                || (explicit < packed_stride && (packed_stride - explicit).saturating_mul(height) <= page)
        };
    if explicit == 0 || looks_like_page_tail {
        packed_stride
    } else {
        explicit
    }
}

fn infer_size_from_backing(
    iovecs: &[RutabagaIovec],
    stride: u32,
    offset: u32,
) -> Option<(u32, u32)> {
    let total: usize = iovecs.iter().map(|iov| iov.len).sum();
    let usable = total.saturating_sub(offset as usize);
    if usable < ResourceFormat::BYTES_PER_PIXEL {
        return None;
    }
    if stride >= ResourceFormat::BYTES_PER_PIXEL as u32 {
        let stride = stride as usize;
        let height = usable / stride;
        let width = stride / ResourceFormat::BYTES_PER_PIXEL;
        if width > 0 && height > 0 {
            return Some((width as u32, height as u32));
        }
    }
    None
}

#[derive(PartialEq, Eq, PartialOrd, Ord)]
pub enum VirtioGpuRing {
    Global,
    ContextSpecific { ctx_id: u32, ring_idx: u8 },
}

struct FenceDescriptor {
    ring: VirtioGpuRing,
    fence_id: u64,
    desc_index: u16,
    len: u32,
}

#[derive(Default)]
pub struct FenceState {
    descs: Vec<FenceDescriptor>,
    completed_fences: BTreeMap<VirtioGpuRing, u64>,
}

#[derive(Copy, Clone, Debug, Default)]
struct AssociatedScanouts(u32);

impl AssociatedScanouts {
    fn enable(&mut self, scanout_id: u32) {
        self.0 |= 1 << scanout_id;
    }

    fn disable(&mut self, scanout_id: u32) {
        self.0 &= !(1 << scanout_id);
    }

    const fn has_any_enabled(self) -> bool {
        self.0 != 0
    }

    fn iter_enabled(self) -> impl Iterator<Item = u32> {
        (0..VIRTIO_GPU_MAX_SCANOUTS).filter(move |i| ((self.0 >> i) & 1) == 1)
    }
}

#[derive(Copy, Clone)]
struct VirtioGpuResource {
    id: u32,
    width: u32,
    height: u32,
    scanouts: AssociatedScanouts,
    format: Option<ResourceFormat>,
    size: u64, // only for blob resources
    shmem_offset: Option<u64>,
    rutabaga_external_mapping: bool,
    /// Bytes per row for blob/dumb scanout. Zero means infer from backing size.
    stride: u32,
    /// Byte offset into guest backing for the first scanout row.
    offset: u32,
}

impl VirtioGpuResource {
    /// Creates a new VirtioGpuResource with the given metadata.  Width and height are used by the
    /// display, while size is useful for hypervisor mapping.
    pub fn new(
        resource_id: u32,
        width: u32,
        height: u32,
        format: Option<ResourceFormat>,
        size: u64,
    ) -> VirtioGpuResource {
        VirtioGpuResource {
            id: resource_id,
            width,
            height,
            scanouts: Default::default(),
            size,
            format,
            shmem_offset: None,
            rutabaga_external_mapping: false,
            stride: 0,
            offset: 0,
        }
    }
}

pub struct VirtioGpuScanout {
    resource_id: u32,
    width: u32,
    height: u32,
}

pub struct VirtioGpu {
    rutabaga: Rutabaga,
    resources: BTreeMap<u32, VirtioGpuResource>,
    fence_state: Arc<Mutex<FenceState>>,
    #[cfg(target_os = "macos")]
    map_sender: Sender<WorkerMessage>,
    scanouts: [Option<VirtioGpuScanout>; VIRTIO_GPU_MAX_SCANOUTS as usize],
    displays: Box<[DisplayInfo]>,
    display_backend: DisplayBackendInstance,
    /// Guest backing attached to 2D resources, used to blit scanout when virgl
    /// `transfer_read` cannot export dumb buffers.
    backing: BTreeMap<u32, Vec<RutabagaIovec>>,
    /// True after the 4 GiB virtio-gpu shm BAR has been HVF-unmapped as a
    /// whole so blob maps can be added as standalone regions. Punching holes
    /// in the original BAR SIGSEGVs the VMM on macOS.
    #[cfg(target_os = "macos")]
    shm_bar_split: bool,
    /// gpu_ptr, shm_dest, size — coherent memcpy fallback when HVF cannot
    /// map the MoltenVK pointer. Copied shm→GPU before submit and GPU→shm
    /// after QueueWaitIdle.
    #[cfg(target_os = "macos")]
    blob_shadows: BTreeMap<u32, (u64, u64, u64)>,
    /// Resource ids whose guest GPA is an HVF mapping of map_ptr or shm pages.
    #[cfg(target_os = "macos")]
    blob_hvf: HashSet<u32>,
}

impl VirtioGpu {
    fn create_fence_handler(
        mem: GuestMemoryMmap,
        queue_ctl: Arc<Mutex<VirtQueue>>,
        fence_state: Arc<Mutex<FenceState>>,
        interrupt: InterruptTransport,
    ) -> RutabagaFenceHandler {
        RutabagaFenceHandler::new(move |completed_fence: RutabagaFence| {
            info!(
                "virgl fence complete id={} ctx={} ring={}",
                completed_fence.fence_id, completed_fence.ctx_id, completed_fence.ring_idx
            );

            let mut queue = queue_ctl.lock().unwrap();
            let mut fence_state = fence_state.lock().unwrap();
            let mut i = 0;

            let ring = match completed_fence.flags & VIRTIO_GPU_FLAG_INFO_RING_IDX {
                0 => VirtioGpuRing::Global,
                _ => VirtioGpuRing::ContextSpecific {
                    ctx_id: completed_fence.ctx_id,
                    ring_idx: completed_fence.ring_idx,
                },
            };

            while i < fence_state.descs.len() {
                debug!("XXX - fence_id: {}", fence_state.descs[i].fence_id);
                if fence_state.descs[i].ring == ring
                    && fence_state.descs[i].fence_id <= completed_fence.fence_id
                {
                    let completed_desc = fence_state.descs.remove(i);
                    debug!(
                        "XXX - found fence: desc_index={}",
                        completed_desc.desc_index
                    );

                    if let Err(e) =
                        queue.add_used(&mem, completed_desc.desc_index, completed_desc.len)
                    {
                        error!("failed to add used elements to the queue: {e:?}");
                    }

                    interrupt.signal_used_queue();
                } else {
                    i += 1;
                }
            }
            // Update the last completed fence for this context.
            // Use max() to avoid a race where an out-of-order completion
            // (e.g., immediate-retire for fence N+1 followed by timeline
            // signal for fence N) would overwrite a higher fence_id with
            // a lower one, causing fence N+1 to be stuck forever.
            let entry = fence_state.completed_fences.entry(ring).or_insert(0);
            *entry = (*entry).max(completed_fence.fence_id);
        })
    }

    /// Start `virgl_render_server` as a subprocess and return a socket descriptor
    /// that virglrenderer will use to send GPU commands to it.
    ///
    /// Venus (Vulkan-over-virtio) requires a running render server: during
    /// `virgl_renderer_init`, the Venus init path calls the `get_server_fd`
    /// callback to obtain a connected socket.  If that returns -1 the Venus
    /// capset never initialises and every guest Vulkan call fails.
    ///
    /// We create a `SOCK_SEQPACKET` socketpair, hand one end to the server
    /// subprocess and return the other end as a `RutabagaDescriptor`; rutabaga
    /// stores it in the callback cookie so `get_server_fd` can return it.
    #[cfg(target_os = "linux")]
    fn start_render_server() -> Option<RutabagaDescriptor> {
        use std::os::unix::process::CommandExt;

        let server_path = env::var("VIRGL_RENDER_SERVER_PATH")
            .unwrap_or_else(|_| "/usr/lib/virglrenderer/virgl_render_server".to_string());

        if !std::path::Path::new(&server_path).exists() {
            warn!(
                "virgl_render_server not found at {server_path}: \
                 Venus Vulkan will be unavailable in the guest"
            );
            return None;
        }

        // socketpair without SOCK_CLOEXEC — both fds are inheritable by default.
        // We set CLOEXEC on client_fd ourselves so the subprocess doesn't get it;
        // server_fd stays inheritable so the server subprocess can use it.
        let mut fds = [0i32; 2];
        let ret =
            unsafe { libc::socketpair(libc::AF_UNIX, libc::SOCK_SEQPACKET, 0, fds.as_mut_ptr()) };
        if ret != 0 {
            warn!(
                "socketpair for virgl_render_server failed: {}",
                std::io::Error::last_os_error()
            );
            return None;
        }
        let [client_fd, server_fd] = fds;

        // Client fd: mark CLOEXEC so the subprocess doesn't inherit it.
        unsafe { libc::fcntl(client_fd, libc::F_SETFD, libc::FD_CLOEXEC) };
        // server_fd: intentionally no CLOEXEC — the subprocess needs it.

        let server_fd_str = server_fd.to_string();

        // When SMOLVM_GPU_DEBUG is set, redirect the render server's stderr to
        // a debug log file so we can see Vulkan loader / driver messages.
        let stderr_stdio = if std::env::var_os("SMOLVM_GPU_DEBUG").is_some() {
            let log_path = std::env::temp_dir().join("virgl_render_server.log");
            std::fs::OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&log_path)
                .map(|f| {
                    info!("virgl_render_server stderr → {}", log_path.display());
                    std::process::Stdio::from(f)
                })
                .unwrap_or_else(|_| std::process::Stdio::null())
        } else {
            std::process::Stdio::null()
        };

        // exec-ready pipe: both fds have O_CLOEXEC.  The child inherits
        // exec_write_fd across fork; the kernel closes it on exec().  The
        // parent's read(exec_read_fd) blocks until that happens, giving a
        // deterministic exec-completed signal before the Vulkan-init sleep.
        let mut exec_pipe_fds: [libc::c_int; 2] = [-1, -1];
        let pipe_ok = unsafe { libc::pipe2(exec_pipe_fds.as_mut_ptr(), libc::O_CLOEXEC) } == 0;
        if !pipe_ok {
            warn!(
                "pipe2 for exec-ready detection failed: {}; \
                 falling back to fixed-duration sleep before Vulkan init",
                std::io::Error::last_os_error()
            );
        }
        let (exec_read_fd, exec_write_fd) = if pipe_ok {
            (exec_pipe_fds[0], exec_pipe_fds[1])
        } else {
            (-1, -1)
        };

        let mut spawn_cmd = std::process::Command::new(&server_path);
        spawn_cmd
            .arg("--socket-fd")
            .arg(&server_fd_str)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(stderr_stdio);
        if std::env::var_os("SMOLVM_GPU_DEBUG").is_some() {
            spawn_cmd.env("VK_LOADER_DEBUG", "all");
        }
        let spawn_result = unsafe {
            spawn_cmd
                .pre_exec(move || {
                    // In the child after fork, before exec: explicitly clear
                    // CLOEXEC on server_fd in case the Rust stdlib set it.
                    libc::fcntl(server_fd, libc::F_SETFD, 0);
                    // Close read end — child does not need it.
                    if exec_read_fd >= 0 {
                        libc::close(exec_read_fd);
                    }
                    // exec_write_fd is O_CLOEXEC; kernel closes it on exec().
                    Ok(())
                })
                .spawn()
        };

        // Close server_fd in the parent — the child has its own copy.
        unsafe { libc::close(server_fd) };
        // Parent closes write end; child's copy is the only one remaining.
        if exec_write_fd >= 0 {
            unsafe { libc::close(exec_write_fd) };
        }

        match spawn_result {
            Ok(_child) => {
                // Wait for exec: read blocks until child's exec_write_fd is closed
                // by the kernel on exec(), confirming the server binary has been
                // loaded.  No additional sleep is needed: the SOCK_SEQPACKET
                // socketpair is blocking, so virglrenderer's first message to the
                // server will block in recvmsg() until the server's event loop
                // processes it and responds.  If virglrenderer init still fails
                // (e.g., non-blocking I/O path), create_rutabaga retries with
                // exponential backoff.
                if exec_read_fd >= 0 {
                    let mut buf = [0u8; 1];
                    unsafe { libc::read(exec_read_fd, buf.as_mut_ptr() as *mut libc::c_void, 1) };
                    unsafe { libc::close(exec_read_fd) };
                }
                // The server runs as an orphaned subprocess; dropping `_child`
                // here does NOT kill it.  It will be reparented to PID 1 when
                // this process exits and will be reaped there.
                Some(unsafe { RutabagaDescriptor::from_raw_descriptor(client_fd) })
            }
            Err(e) => {
                if exec_read_fd >= 0 {
                    unsafe { libc::close(exec_read_fd) };
                }
                warn!("failed to start virgl_render_server: {e}");
                unsafe { libc::close(client_fd) };
                None
            }
        }
    }

    pub fn create_rutabaga(
        mem: GuestMemoryMmap,
        queue_ctl: Arc<Mutex<VirtQueue>>,
        interrupt: InterruptTransport,
        fence_state: Arc<Mutex<FenceState>>,
        virgl_flags: u32,
        export_table: Option<ExportTable>,
    ) -> Option<Rutabaga> {
        if virgl_flags & super::SMOLVM_GPU_2D_DISPLAY != 0 {
            let builder = RutabagaBuilder::new(
                rutabaga_gfx::RutabagaComponentType::Rutabaga2D,
                0,
                0,
            );
            let fence = Self::create_fence_handler(
                mem,
                queue_ctl,
                fence_state,
                interrupt,
            );
            return builder.build(fence, None).ok();
        }

        let xdg_runtime_dir = match env::var("XDG_RUNTIME_DIR") {
            Ok(dir) => dir,
            Err(_) => "/run/user/1000".to_string(),
        };
        let wayland_display = match env::var("WAYLAND_DISPLAY") {
            Ok(display) => display,
            Err(_) => "wayland-0".to_string(),
        };
        let path = PathBuf::from(format!("{xdg_runtime_dir}/{wayland_display}"));

        #[allow(unused_mut)]
        let mut rutabaga_channels: Vec<RutabagaChannel> = vec![RutabagaChannel {
            base_channel: path,
            channel_type: RUTABAGA_CHANNEL_TYPE_WAYLAND,
        }];

        #[cfg(target_os = "linux")]
        if let Ok(x_display) = env::var("DISPLAY") {
            if let Some(x_display) = x_display.strip_prefix(":") {
                let x_path = PathBuf::from(format!("/tmp/.X11-unix/X{x_display}"));
                rutabaga_channels.push(RutabagaChannel {
                    base_channel: x_path,
                    channel_type: RUTABAGA_CHANNEL_TYPE_X11,
                });
            }
        }
        #[cfg(target_os = "linux")]
        if let Ok(pw_sock_dir) = env::var("PIPEWIRE_RUNTIME_DIR")
            .or_else(|_| env::var("XDG_RUNTIME_DIR"))
            .or_else(|_| env::var("USERPROFILE"))
        {
            let name = env::var("PIPEWIRE_REMOTE").unwrap_or_else(|_| "pipewire-0".to_string());
            let mut pw_path = PathBuf::from(pw_sock_dir);
            pw_path.push(name);
            rutabaga_channels.push(RutabagaChannel {
                base_channel: pw_path,
                channel_type: RUTABAGA_CHANNEL_TYPE_PW,
            });
        }
        let rutabaga_channels_opt = Some(rutabaga_channels);

        let builder = RutabagaBuilder::new(
            rutabaga_gfx::RutabagaComponentType::VirglRenderer,
            virgl_flags & !super::SMOLVM_GPU_2D_DISPLAY,
            0,
        )
        .set_rutabaga_channels(rutabaga_channels_opt);
        let builder = if let Some(export_table) = export_table {
            builder.set_export_table(export_table)
        } else {
            builder
        };

        let fence =
            Self::create_fence_handler(mem, queue_ctl.clone(), fence_state.clone(), interrupt);

        #[cfg(target_os = "linux")]
        let render_server_fd = if virgl_flags & (1 << 6) != 0 {
            Self::start_render_server()
        } else {
            None
        };
        #[cfg(not(target_os = "linux"))]
        let render_server_fd: Option<rutabaga_gfx::RutabagaDescriptor> = None;

        // When using a render server, the first build() attempt may fail if
        // the server hasn't finished its Vulkan init yet.  Retry with
        // exponential backoff instead of a fixed sleep: this adapts to
        // fast and slow systems, and success means the server is actually
        // responding — no magic numbers.
        #[cfg(target_os = "linux")]
        let has_render_server = render_server_fd.is_some();

        // Dup the fd so we can retry if the first attempt fails (build()
        // consumes the fd by moving it into the virglrenderer cookie).
        #[cfg(target_os = "linux")]
        let retry_fds: Vec<RutabagaDescriptor> = if has_render_server {
            render_server_fd
                .as_ref()
                .map(|fd| {
                    let mut fds = Vec::new();
                    // Backoff schedule: 10ms, 50ms, 200ms.  Total worst-case
                    // wait ≈ 260ms, similar to the old fixed 300ms but adaptive.
                    for _ in 0..3 {
                        match fd.try_clone() {
                            Ok(dup) => fds.push(dup),
                            Err(_) => break,
                        }
                    }
                    fds
                })
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        match builder.clone().build(fence.clone(), render_server_fd) {
            Ok(rutabaga) => return Some(rutabaga),
            Err(e) => error!(
                "rutabaga build failed virgl_flags={virgl_flags:#x}: {e:?}"
            ),
        }

        // Keep Venus if the extra bits were the problem (e.g. unsupported
        // ASYNC_FENCE_CB). A 2D-only fallback makes the guest ICD report
        // zero GPUs and games fail pickPhysicalDevice.
        let venus_only = (1 << 6) | (1 << 7); // VENUS | NO_VIRGL
        if virgl_flags & venus_only == venus_only && virgl_flags != venus_only {
            warn!(
                "retrying rutabaga with Venus+NO_VIRGL only (was {virgl_flags:#x})"
            );
            let slim = RutabagaBuilder::new(
                rutabaga_gfx::RutabagaComponentType::VirglRenderer,
                venus_only,
                0,
            );
            match slim.build(fence.clone(), None) {
                Ok(rutabaga) => return Some(rutabaga),
                Err(e) => error!("Venus-only rutabaga retry failed: {e:?}"),
            }
        }

        #[cfg(target_os = "linux")]
        if has_render_server {
            const BACKOFF_NS: [i64; 3] = [10_000_000, 50_000_000, 200_000_000];
            for (i, retry_fd) in retry_fds.into_iter().enumerate() {
                let ns = BACKOFF_NS.get(i).copied().unwrap_or(200_000_000);
                warn!(
                    "virglrenderer init failed; retrying after {}ms...",
                    ns / 1_000_000
                );
                unsafe {
                    libc::nanosleep(
                        &libc::timespec {
                            tv_sec: 0,
                            tv_nsec: ns,
                        },
                        std::ptr::null_mut(),
                    );
                }
                if let Ok(rutabaga) = builder.clone().build(fence.clone(), Some(retry_fd)) {
                    return Some(rutabaga);
                }
            }
        }

        None
    }

    pub fn create_fallback_rutabaga(
        mem: GuestMemoryMmap,
        queue_ctl: Arc<Mutex<VirtQueue>>,
        interrupt: InterruptTransport,
        fence_state: Arc<Mutex<FenceState>>,
    ) -> Option<Rutabaga> {
        const VIRGLRENDERER_NO_VIRGL: u32 = 1 << 7;
        let builder = RutabagaBuilder::new(
            rutabaga_gfx::RutabagaComponentType::VirglRenderer,
            VIRGLRENDERER_NO_VIRGL,
            0,
        );

        let fence =
            Self::create_fence_handler(mem, queue_ctl.clone(), fence_state.clone(), interrupt);
        builder.clone().build(fence.clone(), None).ok()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        mem: GuestMemoryMmap,
        queue_ctl: Arc<Mutex<VirtQueue>>,
        interrupt: InterruptTransport,
        virgl_flags: u32,
        #[cfg(target_os = "macos")] map_sender: Sender<WorkerMessage>,
        export_table: Option<ExportTable>,
        displays: Box<[DisplayInfo]>,
        display_backend: DisplayBackend,
    ) -> Self {
        let fence_state = Arc::new(Mutex::new(Default::default()));

        #[cfg(target_os = "macos")]
        install_gpu_abort_logger();

        let rutabaga = match Self::create_rutabaga(
            mem.clone(),
            queue_ctl.clone(),
            interrupt.clone(),
            fence_state.clone(),
            virgl_flags,
            export_table.clone(),
        ) {
            Some(rutabaga) => rutabaga,
            None => {
                error!(
                    "Failed to create virtio_gpu backend virgl_flags={virgl_flags:#x}; \
                     2D-only fallback will leave the guest with no Venus ICD"
                );
                Self::create_fallback_rutabaga(
                    mem.clone(),
                    queue_ctl.clone(),
                    interrupt.clone(),
                    fence_state.clone(),
                )
                .expect("Fallback rutabaga initialization failed")
            }
        };

        let display_backend = display_backend
            .create_instance()
            .expect("Failed to create display backend instance!");

        Self {
            rutabaga,
            resources: Default::default(),
            fence_state,
            scanouts: Default::default(),
            displays,
            display_backend,
            backing: Default::default(),
            #[cfg(target_os = "macos")]
            map_sender,
            #[cfg(target_os = "macos")]
            shm_bar_split: false,
            #[cfg(target_os = "macos")]
            blob_shadows: BTreeMap::new(),
            #[cfg(target_os = "macos")]
            blob_hvf: HashSet::new(),
        }
    }

    // Non-public function -- no doc comment needed!
    fn result_from_query(&mut self, resource_id: u32) -> GpuResponse {
        match self.rutabaga.query(resource_id) {
            Ok(query) => {
                let mut plane_info = Vec::with_capacity(4);
                for plane_index in 0..4 {
                    plane_info.push(GpuResponsePlaneInfo {
                        stride: query.strides[plane_index],
                        offset: query.offsets[plane_index],
                    });
                }
                let format_modifier = query.modifier;
                OkResourcePlaneInfo {
                    format_modifier,
                    plane_info,
                }
            }
            Err(_) => OkNoData,
        }
    }

    pub fn force_ctx_0(&self) {
        self.rutabaga.force_ctx_0()
    }

    /// Polls the virglrenderer component for pending events.
    ///
    /// Call this when the poll descriptor becomes readable so that render-server
    /// responses are processed and fence callbacks fire, unblocking the guest.
    // Used by the Linux virtio-gpu epoll worker; unused on macOS.
    #[allow(dead_code)]
    pub fn event_poll(&self) {
        self.rutabaga.event_poll();
    }

    /// Returns a descriptor that becomes readable when virglrenderer has pending
    /// events (render-server responses ready to be relayed to the guest).
    ///
    /// Returns `None` when virglrenderer is not the active component or when
    /// `virgl_renderer_get_poll_fd()` returns -1.
    #[allow(dead_code)]
    pub fn poll_descriptor(&self) -> Option<RutabagaDescriptor> {
        self.rutabaga.poll_descriptor()
    }

    /// Poll a specific virglrenderer context for pending completions.
    ///
    /// In render server mode, virglrenderer's global poll fd returns -1, so
    /// `event_poll()` has no effect on fence signaling.  Calling this for each
    /// active Venus context ID processes render-server responses and fires
    /// `write_context_fence` callbacks, advancing the seqno that Venus's cpu sync waits on.
    #[allow(dead_code)]
    pub fn context_event_poll(&self, ctx_id: u32) {
        self.rutabaga.context_event_poll(ctx_id);
    }

    /// Returns an epollable fd for per-context render-server completions.
    ///
    /// When `Some(fd)` is returned, the fd fires EPOLLIN when the render server
    /// has completed work for this context.  Register it with epoll and call
    /// `context_event_poll(ctx_id)` on the event.  Returns `None` if virglrenderer
    /// does not provide a per-context poll fd for this context.
    #[allow(dead_code)]
    pub fn context_poll_fd(&self, ctx_id: u32) -> Option<i32> {
        self.rutabaga.context_poll_fd(ctx_id)
    }

    /// Creates a 3D resource with the given properties and resource_id.
    pub fn resource_create_3d(
        &mut self,
        resource_id: u32,
        resource_create_3d: ResourceCreate3D,
    ) -> VirtioGpuResult {
        let format = scanout_format(resource_create_3d.format);
        if format.is_none() {
            debug!(
                "Unknown format {} for resource {}",
                resource_create_3d.format, resource_id
            );
        }

        let resource = VirtioGpuResource::new(
            resource_id,
            resource_create_3d.width,
            resource_create_3d.height,
            format,
            0,
        );

        match self
            .rutabaga
            .resource_create_3d(resource_id, resource_create_3d)
        {
            Ok(()) => {
                self.resources.insert(resource_id, resource);
                Ok(self.result_from_query(resource_id))
            }
            Err(e) => {
                warn!(
                    "rutabaga resource_create_3d({resource_id}) failed: {e:?}; \
                     keeping guest-backed scanout resource {}x{}",
                    resource_create_3d.width, resource_create_3d.height
                );
                self.resources.insert(resource_id, resource);
                Ok(OkNoData)
            }
        }
    }

    /// Releases guest kernel reference on the resource.
    pub fn unref_resource(&mut self, resource_id: u32) -> VirtioGpuResult {
        let resource = self
            .resources
            .remove(&resource_id)
            .ok_or(ErrInvalidResourceId)?;

        if resource.scanouts.has_any_enabled() {
            warn!(
                "The driver requested unref_resource, but resource {resource_id} has \
                     associated scanouts, refusing to delete the resource."
            );
            return Err(ErrUnspec);
        }

        if resource.rutabaga_external_mapping {
            self.rutabaga.unmap(resource_id)?;
        }

        self.backing.remove(&resource_id);
        self.rutabaga.unref_resource(resource_id)?;
        Ok(OkNoData)
    }

    /// Attach a blob resource to a scanout. Blob resources are created without
    /// width/height/format; the SET_SCANOUT_BLOB command supplies them.
    pub fn set_scanout_blob(
        &mut self,
        scanout_id: u32,
        resource_id: u32,
        rect_width: u32,
        rect_height: u32,
        width: u32,
        height: u32,
        format: u32,
        strides: [u32; 4],
        offsets: [u32; 4],
    ) -> VirtioGpuResult {
        let inferred = self.backing.get(&resource_id).and_then(|iovecs| {
            infer_size_from_backing(iovecs, strides[0], offsets[0])
        });
        let parsed_format = scanout_format(format).unwrap_or_else(|| {
            warn!(
                "scanout blob format {format:#x} unknown; defaulting to BGRA for resource {resource_id}"
            );
            ResourceFormat::BGRA
        });

        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(ErrInvalidResourceId)?;
        if width != 0 {
            resource.width = width;
        }
        if height != 0 {
            resource.height = height;
        }
        if let Some((inferred_w, inferred_h)) = inferred {
            if resource.width == 0 {
                resource.width = inferred_w;
            }
            if resource.height == 0 {
                resource.height = inferred_h;
            }
        }
        resource.format = Some(parsed_format);
        resource.stride = strides[0];
        resource.offset = offsets[0];

        let rect_width = if rect_width == 0 {
            resource.width
        } else {
            rect_width
        };
        let rect_height = if rect_height == 0 {
            resource.height
        } else {
            rect_height
        };
        if gpu_debug_enabled() {
            info!(
                "SET_SCANOUT_BLOB scanout={scanout_id} resource={resource_id} \
                 {}x{} stride={} format={format:#x} rect={rect_width}x{rect_height}",
                resource.width, resource.height, resource.stride
            );
        }
        self.set_scanout(scanout_id, resource_id, rect_width, rect_height)
    }

    pub fn set_scanout(
        &mut self,
        scanout_id: u32,
        resource_id: u32,
        width: u32,
        height: u32,
    ) -> VirtioGpuResult {
        if (scanout_id as usize) >= self.scanouts.len() {
            return Err(ErrInvalidScanoutId);
        }

        if let Some(old_resource_id) = self.scanouts[scanout_id as usize]
            .as_ref()
            .map(|scanout| scanout.resource_id)
        {
            if let Some(resource) = self.resources.get_mut(&old_resource_id) {
                resource.scanouts.disable(scanout_id);
            }
        }

        // Virtio spec: "The driver can use resource_id = 0 to disable a scanout."
        if resource_id == 0 {
            debug!("Disabling scanout {scanout_id:?}");
            self.scanouts[scanout_id as usize] = None;
            self.display_backend.disable_scanout(scanout_id)?;
            return Ok(OkNoData);
        }

        let display = self
            .displays
            .get(scanout_id as usize)
            .ok_or(ErrInvalidScanoutId)?;
        let display_width = display.width;
        let display_height = display.height;
        let inferred = self.backing.get(&resource_id).and_then(|iovecs| {
            let resource = self.resources.get(&resource_id)?;
            infer_size_from_backing(iovecs, resource.stride, resource.offset)
        });

        let (width, height, format) = {
            let resource = self
                .resources
                .get_mut(&resource_id)
                .ok_or(ErrInvalidResourceId)?;
            if resource.width == 0 || resource.height == 0 {
                if let Some((inferred_w, inferred_h)) = inferred {
                    if resource.width == 0 {
                        resource.width = inferred_w;
                    }
                    if resource.height == 0 {
                        resource.height = inferred_h;
                    }
                }
            }
            if resource.format.is_none() {
                warn!(
                    "scanout resource {resource_id} missing format; defaulting to BGRA"
                );
                resource.format = Some(ResourceFormat::BGRA);
            }
            let Some((width, height)) = resolve_scanout_size(
                width,
                height,
                resource.width,
                resource.height,
                display_width,
                display_height,
            ) else {
                warn!(
                    "scanout {scanout_id} resource {resource_id} has unusable size \
                     request={width}x{height} resource={}x{} display={display_width}x{display_height}",
                    resource.width, resource.height
                );
                return Err(ErrInvalidParameter);
            };
            if resource.width == 0 {
                resource.width = width;
            }
            if resource.height == 0 {
                resource.height = height;
            }
            resource.scanouts.enable(scanout_id);
            (
                width,
                height,
                resource
                    .format
                    .expect("scanout format is defaulted before enable"),
            )
        };

        if let Err(e) = self.display_backend.configure_scanout(
            scanout_id,
            display_width,
            display_height,
            width,
            height,
            format,
        ) {
            if let Some(resource) = self.resources.get_mut(&resource_id) {
                resource.scanouts.disable(scanout_id);
            }
            warn!(
                "configure_scanout({scanout_id}, {width}x{height}, {format:?}) failed: {e:?}"
            );
            return Err(e.into());
        }

        self.scanouts[scanout_id as usize] = Some(VirtioGpuScanout {
            resource_id,
            width,
            height,
        });
        if gpu_debug_enabled() {
            info!("SET_SCANOUT scanout={scanout_id} resource={resource_id} {width}x{height}");
        }
        Ok(OkNoData)
    }

    fn read_2d_resource(
        rutabaga: &mut Rutabaga,
        resource: VirtioGpuResource,
        width: u32,
        height: u32,
        output: &mut [u8],
    ) -> VirtioGpuResult {
        let transfer = Transfer3D {
            x: 0,
            y: 0,
            z: 0,
            w: width,
            h: height,
            d: 1,
            level: 0,
            stride: width * ResourceFormat::BYTES_PER_PIXEL as u32,
            layer_stride: 0,
            offset: 0,
        };

        rutabaga.transfer_read(0, resource.id, transfer, Some(IoSliceMut::new(output)))?;

        Ok(OkNoData)
    }

    /// If the resource is the scanout resource, flush it to the display.
    pub fn flush_resource(&mut self, resource_id: u32, rect: Rect) -> VirtioGpuResult {
        if resource_id == 0 {
            return Ok(OkNoData);
        }

        let resource = *self
            .resources
            .get(&resource_id)
            .ok_or(ErrInvalidResourceId)?;

        let mut scanout_ids: Vec<u32> = resource.scanouts.iter_enabled().collect();
        if scanout_ids.is_empty() {
            for (idx, scanout) in self.scanouts.iter().enumerate() {
                if scanout
                    .as_ref()
                    .is_some_and(|scanout| scanout.resource_id == resource_id)
                {
                    scanout_ids.push(idx as u32);
                }
            }
        }
        if gpu_debug_enabled() {
            info!(
                "RESOURCE_FLUSH resource={resource_id} scanouts={scanout_ids:?} \
                 backing={} {}x{}",
                self.backing.contains_key(&resource_id),
                resource.width,
                resource.height
            );
        }
        if scanout_ids.is_empty() {
            return Ok(OkNoData);
        }

        for scanout_id in scanout_ids {
            let scanout = self.scanouts[scanout_id as usize]
                .as_ref()
                .ok_or(ErrInvalidScanoutId)?;
            let (width, height) = (scanout.width, scanout.height);
            let present_rect = if rect.width == 0 || rect.height == 0 {
                Rect {
                    x: 0,
                    y: 0,
                    width,
                    height,
                }
            } else {
                rect
            };
            let (frame_id, buffer) = self.display_backend.alloc_frame(scanout_id)?;
            let copied_from_backing = self.backing.get(&resource_id).is_some_and(|iovecs| {
                copy_linear_iovecs_to_packed(
                    iovecs,
                    resource.width,
                    resource.height,
                    width,
                    height,
                    buffer,
                    resource.stride,
                    resource.offset,
                )
            });
            if !copied_from_backing {
                if let Err(e) =
                    Self::read_2d_resource(&mut self.rutabaga, resource, width, height, buffer)
                {
                    log::error!(
                        "Failed to read resource {resource_id} for scanout {scanout_id}: {e}"
                    );
                    // Still present the (zeroed) buffer so the display backend
                    // recycles it instead of getting stuck OutOfBuffers.
                }
            }
            self.display_backend
                .present_frame(scanout_id, frame_id, Some(&present_rect))?
        }

        #[cfg(windows)]
        match self.rutabaga.resource_flush(resource_id) {
            Ok(_) => return Ok(OkNoData),
            Err(RutabagaError::Unsupported) => {}
            Err(e) => return Err(ErrRutabaga(e)),
        }

        Ok(OkNoData)
    }

    pub fn display_info(&self) -> VirtioGpuResult {
        let display_info = self
            .displays
            .iter()
            .map(|d| (d.width, d.height, true))
            .collect();

        Ok(OkDisplayInfo(display_info))
    }

    pub fn get_edid(&self, scanout_id: u32) -> VirtioGpuResult {
        let display = self
            .displays
            .get(scanout_id as usize)
            .ok_or(ErrInvalidScanoutId)?;

        Ok(OkEdid(display.edid_bytes()))
    }

    /// Copies data to host resource from the attached iovecs. Can also be used to flush caches.
    pub fn transfer_write(
        &mut self,
        ctx_id: u32,
        resource_id: u32,
        transfer: Transfer3D,
    ) -> VirtioGpuResult {
        self.rutabaga
            .transfer_write(ctx_id, resource_id, transfer)?;
        Ok(OkNoData)
    }

    /// Copies data from the host resource to:
    ///    1) To the optional volatile slice
    ///    2) To the host resource's attached iovecs
    ///
    /// Can also be used to invalidate caches.
    pub fn transfer_read(
        &mut self,
        _ctx_id: u32,
        _resource_id: u32,
        _transfer: Transfer3D,
        _buf: Option<VolatileSlice>,
    ) -> VirtioGpuResult {
        // Guest TRANSFER_FROM_HOST_3D is not required for pixman/dumb scanout.
        // Returning success keeps the GPU worker alive if a compositor issues it.
        Ok(OkNoData)
    }

    /// Attaches backing memory to the given resource, represented by a `Vec` of `(address, size)`
    /// tuples in the guest's physical address space. Converts to RutabagaIovec from the memory
    /// mapping.
    pub fn attach_backing(
        &mut self,
        resource_id: u32,
        mem: &GuestMemoryMmap,
        vecs: Vec<(GuestAddress, usize)>,
    ) -> VirtioGpuResult {
        let rutabaga_iovecs = sglist_to_rutabaga_iovecs(&vecs[..], mem).map_err(|_| ErrUnspec)?;
        self.backing.insert(resource_id, rutabaga_iovecs.clone());
        if let Err(e) = self.rutabaga.attach_backing(resource_id, rutabaga_iovecs) {
            warn!(
                "rutabaga attach_backing({resource_id}) failed: {e:?}; \
                 using guest iovecs for scanout blit"
            );
        }
        Ok(OkNoData)
    }

    /// Detaches any previously attached iovecs from the resource.
    pub fn detach_backing(&mut self, resource_id: u32) -> VirtioGpuResult {
        self.backing.remove(&resource_id);
        if let Err(e) = self.rutabaga.detach_backing(resource_id) {
            debug!("rutabaga detach_backing({resource_id}) failed: {e:?}");
        }
        Ok(OkNoData)
    }

    /// Returns a uuid for the resource.
    pub fn resource_assign_uuid(&self, resource_id: u32) -> VirtioGpuResult {
        if !self.resources.contains_key(&resource_id) {
            return Err(ErrInvalidResourceId);
        }

        // TODO(stevensd): use real uuids once the virtio wayland protocol is updated to
        // handle more than 32 bits. For now, the virtwl driver knows that the uuid is
        // actually just the resource id.
        let mut uuid: [u8; 16] = [0; 16];
        for (idx, byte) in resource_id.to_be_bytes().iter().enumerate() {
            uuid[12 + idx] = *byte;
        }
        Ok(OkResourceUuid { uuid })
    }

    /// Gets rutabaga's capset information associated with `index`.
    pub fn get_capset_info(&self, index: u32) -> VirtioGpuResult {
        let (capset_id, version, size) = self.rutabaga.get_capset_info(index)?;
        Ok(OkCapsetInfo {
            capset_id,
            version,
            size,
        })
    }

    /// Gets a capset from rutabaga.
    pub fn get_capset(&self, capset_id: u32, version: u32) -> VirtioGpuResult {
        let capset = self.rutabaga.get_capset(capset_id, version)?;
        Ok(OkCapset(capset))
    }

    /// Creates a rutabaga context.
    pub fn create_context(
        &mut self,
        ctx_id: u32,
        context_init: u32,
        context_name: Option<&str>,
    ) -> VirtioGpuResult {
        self.rutabaga
            .create_context(ctx_id, context_init, context_name)?;
        Ok(OkNoData)
    }

    /// Destroys a rutabaga context.
    pub fn destroy_context(&mut self, ctx_id: u32) -> VirtioGpuResult {
        self.rutabaga.destroy_context(ctx_id)?;
        Ok(OkNoData)
    }

    /// Attaches a resource to a rutabaga context.
    pub fn context_attach_resource(&mut self, ctx_id: u32, resource_id: u32) -> VirtioGpuResult {
        self.rutabaga.context_attach_resource(ctx_id, resource_id)?;
        Ok(OkNoData)
    }

    /// Detaches a resource from a rutabaga context.
    pub fn context_detach_resource(&mut self, ctx_id: u32, resource_id: u32) -> VirtioGpuResult {
        self.rutabaga.context_detach_resource(ctx_id, resource_id)?;
        Ok(OkNoData)
    }

    /// Submits a command buffer to a rutabaga context.
    pub fn submit_command(
        &mut self,
        ctx_id: u32,
        commands: &mut [u8],
        fence_ids: &[u64],
    ) -> VirtioGpuResult {
        #[cfg(target_os = "macos")]
        self.copy_shadows_to_gpu();
        self.rutabaga.submit_command(ctx_id, commands, fence_ids)?;
        #[cfg(target_os = "macos")]
        self.refresh_present_shadows();
        Ok(OkNoData)
    }

    #[cfg(target_os = "macos")]
    fn copy_shadows_to_gpu(&self) {
        for &(gpu_ptr, dest, size) in self.blob_shadows.values() {
            copy_blob_bytes(dest, gpu_ptr, size);
        }
    }

    #[cfg(target_os = "macos")]
    pub fn refresh_present_shadows(&self) {
        use std::sync::atomic::{AtomicU32, Ordering};
        static LOGS: AtomicU32 = AtomicU32::new(0);
        for &(gpu_ptr, dest, size) in self.blob_shadows.values() {
            copy_blob_bytes(gpu_ptr, dest, size);
            let n = LOGS.fetch_add(1, Ordering::Relaxed);
            if n < 8 || n % 32 == 0 {
                let (src_off, src_nz) = blob_shadow_sample(gpu_ptr, size);
                let (dst_off, dst_nz) = blob_shadow_sample(dest, size);
                info!(
                    "present-shadow n={n} src={gpu_ptr:#x} dest={dest:#x} size={size} src_first_nz={src_off} src_nz={src_nz} dst_first_nz={dst_off} dst_nz={dst_nz}"
                );
            }
        }
    }

    /// Creates a fence with the RutabagaFence that can be used to determine when the previous
    /// command completed.
    /// Drain in-process Venus so write_fence can run on this thread.
    #[cfg(target_os = "macos")]
    pub fn drain_virgl(&self, ctx_id: u32) {
        self.event_poll();
        self.context_event_poll(0);
        self.context_event_poll(ctx_id);
        self.refresh_present_shadows();
    }

    pub fn create_fence(&mut self, rutabaga_fence: RutabagaFence) -> VirtioGpuResult {
        self.rutabaga.create_fence(rutabaga_fence)?;
        Ok(OkNoData)
    }

    pub fn process_fence(
        &mut self,
        ring: VirtioGpuRing,
        fence_id: u64,
        desc_index: u16,
        len: u32,
    ) -> bool {
        // In case the fence is signaled immediately after creation, don't add a return
        // FenceDescriptor.
        let mut fence_state = self.fence_state.lock().unwrap();
        if fence_id > *fence_state.completed_fences.get(&ring).unwrap_or(&0) {
            fence_state.descs.push(FenceDescriptor {
                ring,
                fence_id,
                desc_index,
                len,
            });

            false
        } else {
            true
        }
    }

    /// Creates a blob resource using rutabaga.
    pub fn resource_create_blob(
        &mut self,
        ctx_id: u32,
        resource_id: u32,
        resource_create_blob: ResourceCreateBlob,
        vecs: Vec<(GuestAddress, usize)>,
        mem: &GuestMemoryMmap,
    ) -> VirtioGpuResult {
        let mut rutabaga_iovecs = None;

        if resource_create_blob.blob_flags & VIRTIO_GPU_BLOB_FLAG_CREATE_GUEST_HANDLE != 0 {
            warn!("GUEST_HANDLE blob create is unimplemented");
            return Err(ErrUnspec);
        } else if resource_create_blob.blob_mem != VIRTIO_GPU_BLOB_MEM_HOST3D {
            rutabaga_iovecs =
                Some(sglist_to_rutabaga_iovecs(&vecs[..], mem).map_err(|_| ErrUnspec)?);
        }

        if let Some(iovecs) = &rutabaga_iovecs {
            self.backing.insert(resource_id, iovecs.clone());
        }

        if let Err(e) = self.rutabaga.resource_create_blob(
            ctx_id,
            resource_id,
            resource_create_blob,
            rutabaga_iovecs,
            None,
        ) {
            if self.backing.contains_key(&resource_id) {
                warn!(
                    "rutabaga resource_create_blob({resource_id}) failed: {e:?}; \
                     keeping guest-backed scanout blob"
                );
            } else {
                return Err(ErrUnspec);
            }
        }

        let resource = VirtioGpuResource::new(resource_id, 0, 0, None, resource_create_blob.size);

        self.resources.insert(resource_id, resource);
        Ok(self.result_from_query(resource_id))
    }

    /// Uses the hypervisor to map the rutabaga blob resource.
    ///
    /// When sandboxing is disabled, external_blob is unset and opaque fds are mapped by
    /// rutabaga as ExternalMapping.
    /// When sandboxing is enabled, external_blob is set and opaque fds must be mapped in the
    /// hypervisor process by Vulkano using metadata provided by Rutabaga::vulkan_info().
    #[cfg(all(not(feature = "virgl_resource_map2"), target_os = "linux"))]
    pub fn resource_map_blob(
        &mut self,
        resource_id: u32,
        shm_region: &VirtioShmRegion,
        offset: u64,
    ) -> VirtioGpuResult {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(ErrInvalidResourceId)?;

        let map_info = self.rutabaga.map_info(resource_id).map_err(|_| ErrUnspec)?;

        if let Ok(export) = self.rutabaga.export_blob(resource_id) {
            if export.handle_type != RUTABAGA_MEM_HANDLE_TYPE_OPAQUE_FD {
                let prot = match map_info & RUTABAGA_MAP_ACCESS_MASK {
                    RUTABAGA_MAP_ACCESS_READ => libc::PROT_READ,
                    RUTABAGA_MAP_ACCESS_WRITE => libc::PROT_WRITE,
                    RUTABAGA_MAP_ACCESS_RW => libc::PROT_READ | libc::PROT_WRITE,
                    _ => panic!("unexpected prot mode for mapping"),
                };

                if offset + resource.size > shm_region.size as u64 {
                    error!("mapping DOES NOT FIT");
                }
                let addr = shm_region.host_addr + offset;
                debug!(
                    "mapping: host_addr={:x}, addr={:x}, size={}",
                    shm_region.host_addr, addr, resource.size
                );
                let ret = unsafe {
                    libc::mmap(
                        addr as *mut libc::c_void,
                        resource.size as usize,
                        prot,
                        libc::MAP_SHARED | libc::MAP_FIXED,
                        export.os_handle.as_raw_fd(),
                        0 as libc::off_t,
                    )
                };
                if ret == libc::MAP_FAILED {
                    return Err(ErrUnspec);
                }
            } else {
                return Err(ErrUnspec);
            }
        } else {
            return Err(ErrUnspec);
        }

        resource.shmem_offset = Some(offset);
        // Access flags not a part of the virtio-gpu spec.
        Ok(OkMapInfo {
            map_info: map_info & RUTABAGA_MAP_CACHE_MASK,
        })
    }
    #[cfg(all(feature = "virgl_resource_map2", target_os = "linux"))]
    pub fn resource_map_blob(
        &mut self,
        resource_id: u32,
        shm_region: &VirtioShmRegion,
        offset: u64,
    ) -> VirtioGpuResult {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(ErrInvalidResourceId)?;

        let map_info = self.rutabaga.map_info(resource_id).map_err(|_| ErrUnspec)?;

        let prot = match map_info & RUTABAGA_MAP_ACCESS_MASK {
            RUTABAGA_MAP_ACCESS_READ => libc::PROT_READ,
            RUTABAGA_MAP_ACCESS_WRITE => libc::PROT_WRITE,
            RUTABAGA_MAP_ACCESS_RW => libc::PROT_READ | libc::PROT_WRITE,
            _ => panic!("unexpected prot mode for mapping"),
        };

        if offset + resource.size > shm_region.size as u64 {
            error!("resource map doesn't fit in shm region");
            return Err(ErrUnspec);
        }
        let addr = shm_region.host_addr + offset;

        if let Ok(export) = self.rutabaga.export_blob(resource_id) {
            // SHM and DMABUF are both regular host fds whose pages can be exposed
            // to the guest by mmap'ing them directly into the virtio shm region.
            // For SHM (memfd) this has always worked. For DMABUF it had been
            // delegated to virgl_renderer_resource_map2, which only handles
            // virglrenderer-allocated GPU memory and silently no-ops for external
            // dma-bufs — leaving the guest blob backed by zero pages. That broke
            // muvm camera capture, where the v4l2 source exports kernel buffers
            // via VIDIOC_EXPBUF as dma-bufs, the muvm bridge forwards the fd
            // across SCM_RIGHTS, libkrun classifies it as DMABUF, and the guest's
            // CREATE_BLOB allocates a host-backed-by-nothing blob. Mapping the
            // dma-buf fd directly here gives the guest real, live pages.
            if export.handle_type == RUTABAGA_MEM_HANDLE_TYPE_SHM
                || export.handle_type == RUTABAGA_MEM_HANDLE_TYPE_DMABUF
            {
                let ret = unsafe {
                    libc::mmap(
                        addr as *mut libc::c_void,
                        resource.size as usize,
                        prot,
                        libc::MAP_SHARED | libc::MAP_FIXED,
                        export.os_handle.as_raw_fd(),
                        0 as libc::off_t,
                    )
                };
                if ret == libc::MAP_FAILED {
                    error!(
                        "failed to mmap resource in shm region (handle_type={:#x})",
                        export.handle_type
                    );
                    return Err(ErrUnspec);
                }
            } else {
                self.rutabaga.resource_map(
                    resource_id,
                    addr,
                    resource.size,
                    prot,
                    libc::MAP_SHARED | libc::MAP_FIXED,
                )?;
            }
        }

        resource.shmem_offset = Some(offset);
        // Access flags not a part of the virtio-gpu spec.
        Ok(OkMapInfo {
            map_info: map_info & RUTABAGA_MAP_CACHE_MASK,
        })
    }
    #[cfg(target_os = "macos")]
    pub fn resource_map_blob(
        &mut self,
        resource_id: u32,
        shm_region: &VirtioShmRegion,
        offset: u64,
    ) -> VirtioGpuResult {
        let resource_size = self
            .resources
            .get(&resource_id)
            .ok_or(ErrInvalidResourceId)?
            .size;

        // MoltenVK blobs are not dma-bufs. virglrenderer still gives a host
        // VA via map_ptr. Unmap the whole shm BAR once, then HVF-map each
        // blob as its own region (Mesa Venus / KVM_SET_USER_MEMORY_REGION).
        let map_info = match self.rutabaga.map_info(resource_id) {
            Ok(info) => info,
            Err(e) => {
                error!("resource_map_blob({resource_id}): map_info failed: {e:?}");
                return Err(ErrUnspec);
            }
        };
        let map_ptr = match self.rutabaga.map(resource_id) {
            Ok(mapping) => {
                info!(
                    "resource_map_blob({resource_id}): virgl map ptr={:#x} size={}",
                    mapping.ptr, mapping.size
                );
                mapping.ptr
            }
            Err(e) => {
                warn!("resource_map_blob({resource_id}): virgl map failed {e:?}; using cached map_ptr");
                match self.rutabaga.map_ptr(resource_id) {
                    Ok(ptr) => ptr,
                    Err(e2) => {
                        error!("resource_map_blob({resource_id}): map_ptr failed: {e2:?}");
                        return Err(ErrUnspec);
                    }
                }
            }
        };

        if offset.saturating_add(resource_size) > shm_region.size as u64 {
            error!(
                "resource_map_blob({resource_id}): offset={offset:#x} size={} does not fit shm {}",
                resource_size, shm_region.size
            );
            return Err(ErrUnspec);
        }

        let guest_addr = shm_region.guest_addr + offset;
        let dest = shm_region.host_addr + offset;
        info!(
            "resource_map_blob({resource_id}): map_ptr={map_ptr:#x} guest={guest_addr:#x} host={dest:#x} size={} map_info={map_info:#x}",
            resource_size
        );
        if !self.shm_bar_split {
            match hvf_unmap_blob(&self.map_sender, shm_region.guest_addr, shm_region.size as u64)
            {
                Ok(()) => info!(
                    "resource_map_blob: unmapped shm BAR guest={:#x} size={} for standalone blobs",
                    shm_region.guest_addr, shm_region.size
                ),
                Err(e) => warn!(
                    "resource_map_blob: shm BAR unmap failed ({e:?}); continuing with per-blob maps"
                ),
            }
            self.shm_bar_split = true;
        }
        if hvf_map_blob(&self.map_sender, map_ptr, guest_addr, resource_size).is_ok() {
            self.blob_hvf.insert(resource_id);
            info!(
                "resource_map_blob({resource_id}): HVF live map_ptr={map_ptr:#x} guest={guest_addr:#x} size={resource_size}"
            );
        } else {
            hvf_map_blob(&self.map_sender, dest, guest_addr, resource_size)?;
            self.blob_hvf.insert(resource_id);
            self.blob_shadows
                .insert(resource_id, (map_ptr, dest, resource_size));
            copy_blob_bytes(map_ptr, dest, resource_size);
            info!(
                "resource_map_blob({resource_id}): HVF shm-pages + shadow dest={dest:#x} src={map_ptr:#x} size={resource_size}"
            );
        }

        self.resources
            .get_mut(&resource_id)
            .ok_or(ErrInvalidResourceId)?
            .shmem_offset = Some(offset);
        Ok(OkMapInfo {
            map_info: map_info & RUTABAGA_MAP_CACHE_MASK,
        })
    }

    /// Uses the hypervisor to unmap the blob resource.
    #[cfg(target_os = "linux")]
    pub fn resource_unmap_blob(
        &mut self,
        resource_id: u32,
        shm_region: &VirtioShmRegion,
    ) -> VirtioGpuResult {
        let resource = self
            .resources
            .get_mut(&resource_id)
            .ok_or(ErrInvalidResourceId)?;

        let shmem_offset = resource.shmem_offset.ok_or(ErrUnspec)?;

        let addr = shm_region.host_addr + shmem_offset;

        let ret = unsafe {
            libc::mmap(
                addr as *mut libc::c_void,
                resource.size as usize,
                libc::PROT_NONE,
                libc::MAP_ANONYMOUS | libc::MAP_PRIVATE | libc::MAP_FIXED,
                -1,
                0_i64,
            )
        };
        if ret == libc::MAP_FAILED {
            panic!("UNMAP failed");
        }

        resource.shmem_offset = None;

        Ok(OkNoData)
    }
    #[cfg(target_os = "macos")]
    pub fn resource_unmap_blob(
        &mut self,
        resource_id: u32,
        shm_region: &VirtioShmRegion,
    ) -> VirtioGpuResult {
        let (shmem_offset, resource_size) = {
            let resource = self
                .resources
                .get(&resource_id)
                .ok_or(ErrInvalidResourceId)?;
            (resource.shmem_offset.ok_or(ErrUnspec)?, resource.size)
        };
        let guest_addr = shm_region.guest_addr + shmem_offset;
        info!("resource_unmap_blob({resource_id}): guest={guest_addr:#x} size={resource_size}");
        if self.blob_hvf.remove(&resource_id) {
            let _ = hvf_unmap_blob(&self.map_sender, guest_addr, resource_size);
        }
        self.blob_shadows.remove(&resource_id);
        let _ = self.rutabaga.unmap(resource_id);
        if let Some(resource) = self.resources.get_mut(&resource_id) {
            resource.shmem_offset = None;
        }
        Ok(OkNoData)
    }
}
#[cfg(test)]
mod test {
    use crate::virtio::gpu::protocol::VIRTIO_GPU_MAX_SCANOUTS;

    #[test]
    fn test_virtio_gpu_associated_scanouts() {
        use super::AssociatedScanouts;

        let mut scanouts = AssociatedScanouts::default();

        assert!(!scanouts.has_any_enabled());
        assert_eq!(scanouts.iter_enabled().next(), None);

        scanouts.enable(1);
        assert!(scanouts.has_any_enabled());
        scanouts.disable(1);
        assert!(!scanouts.has_any_enabled());

        (0..VIRTIO_GPU_MAX_SCANOUTS).for_each(|scanout| scanouts.enable(scanout));
        assert!(scanouts.has_any_enabled());
        assert_eq!(
            scanouts.iter_enabled().collect::<Vec<u32>>(),
            (0..VIRTIO_GPU_MAX_SCANOUTS).collect::<Vec<u32>>()
        );

        (0..VIRTIO_GPU_MAX_SCANOUTS)
            .filter(|&i| i % 2 == 0)
            .for_each(|scanout| scanouts.disable(scanout));
        assert_eq!(
            scanouts.iter_enabled().collect::<Vec<u32>>(),
            (1..VIRTIO_GPU_MAX_SCANOUTS)
                .step_by(2)
                .collect::<Vec<u32>>()
        );

        (0..VIRTIO_GPU_MAX_SCANOUTS)
            .filter(|&i| i % 2 != 0)
            .for_each(|scanout| scanouts.disable(scanout));
        assert!(!scanouts.has_any_enabled());

        scanouts.disable(3);
        scanouts.disable(3);
        assert!(!scanouts.has_any_enabled());
    }

    #[test]
    fn scanout_format_accepts_virtio_and_drm_fourcc() {
        use super::{scanout_format, ResourceFormat, DRM_FORMAT_XRGB8888, DRM_FORMAT_ARGB8888};

        assert_eq!(scanout_format(1), Some(ResourceFormat::BGRA));
        assert_eq!(scanout_format(2), Some(ResourceFormat::BGRX));
        assert_eq!(scanout_format(DRM_FORMAT_XRGB8888), Some(ResourceFormat::XRGB));
        assert_eq!(scanout_format(DRM_FORMAT_ARGB8888), Some(ResourceFormat::ARGB));
        assert_eq!(scanout_format(0xdead_beef), None);
    }

    #[test]
    fn resolve_scanout_size_clamps_to_display() {
        use super::resolve_scanout_size;

        assert_eq!(
            resolve_scanout_size(1920, 1200, 1920, 1200, 1440, 900),
            Some((1440, 900))
        );
        assert_eq!(
            resolve_scanout_size(0, 0, 1440, 900, 1440, 900),
            Some((1440, 900))
        );
        assert_eq!(resolve_scanout_size(800, 600, 0, 0, 1440, 900), Some((800, 600)));
        assert_eq!(resolve_scanout_size(0, 0, 0, 0, 1440, 900), None);
    }

    #[test]
    fn copy_linear_iovecs_to_packed_blits_guest_rows() {
        use super::{copy_linear_iovecs_to_packed, RutabagaIovec};

        let width = 2u32;
        let height = 2u32;
        let mut src: Vec<u8> = vec![
            10, 20, 30, 40, 11, 21, 31, 41, 12, 22, 32, 42, 13, 23, 33, 43,
        ];
        let iov = RutabagaIovec {
            base: src.as_mut_ptr() as *mut libc::c_void,
            len: src.len(),
        };
        let mut dest = vec![0u8; 16];
        assert!(copy_linear_iovecs_to_packed(
            &[iov],
            width,
            height,
            width,
            height,
            &mut dest,
            0,
            0,
        ));
        assert_eq!(dest, src);
    }

    #[test]
    fn copy_linear_iovecs_to_packed_handles_stride_padding() {
        use super::{copy_linear_iovecs_to_packed, RutabagaIovec};

        let width = 1u32;
        let height = 2u32;
        let mut src: Vec<u8> = vec![1, 2, 3, 4, 9, 9, 9, 9, 5, 6, 7, 8, 9, 9, 9, 9];
        let iov = RutabagaIovec {
            base: src.as_mut_ptr() as *mut libc::c_void,
            len: src.len(),
        };
        let mut dest = vec![0u8; 8];
        assert!(copy_linear_iovecs_to_packed(
            &[iov],
            width,
            height,
            width,
            height,
            &mut dest,
            8,
            0,
        ));
        assert_eq!(dest, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn copy_linear_iovecs_to_packed_ignores_tail_page_padding() {
        use super::{copy_linear_iovecs_to_packed, RutabagaIovec};

        let width = 2u32;
        let height = 2u32;
        let mut src: Vec<u8> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99, 99, 99, 99, 99, 99, 99,
            99,
        ];
        let iov = RutabagaIovec {
            base: src.as_mut_ptr() as *mut libc::c_void,
            len: src.len(),
        };
        let mut dest = vec![0u8; 16];
        assert!(copy_linear_iovecs_to_packed(
            &[iov],
            width,
            height,
            width,
            height,
            &mut dest,
            0,
            0,
        ));
        assert_eq!(dest, src[..16]);
    }

    #[test]
    fn copy_linear_iovecs_to_packed_ignores_too_small_explicit_stride() {
        use super::{copy_linear_iovecs_to_packed, RutabagaIovec};

        let width = 2u32;
        let height = 2u32;
        let mut src: Vec<u8> = vec![
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99, 99, 99, 99,
        ];
        let iov = RutabagaIovec {
            base: src.as_mut_ptr() as *mut libc::c_void,
            len: src.len(),
        };
        let mut dest = vec![0u8; 16];
        assert!(copy_linear_iovecs_to_packed(
            &[iov],
            width,
            height,
            width,
            height,
            &mut dest,
            7,
            0,
        ));
        assert_eq!(dest, src[..16]);
    }
}
