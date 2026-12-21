//! Hardware-accelerated video playback through dynamically loaded `libmpv-2.dll`.
//!
//! Audio stays in `rodio`; mpv runs silent (`ao=null`, `audio=no`), decodes with the GPU
//! (`hwdec=auto-copy-safe` -> D3D11VA / DXVA2 / NVDEC copy-back on Windows), buffers up to
//! 256 MiB ahead and 128 MiB back for instant seeking, and renders frames straight into an
//! OpenGL FBO that `egui_glow` paints with zero CPU readback.
//!
//! On platforms without `libmpv-2.dll` (or when the app runs on the opt-in wgpu renderer),
//! [`active`] returns `false` and [`crate::video::Player`] falls back to OpenH264.

use std::collections::{HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_double, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use bytes::Bytes;
use eframe::glow::{self, HasContext};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use crate::audio::AudioStatus;
use crate::innertube::VideoStream;

// ---------------------------------------------------------------------------- C ABI

#[repr(C)]
struct MpvHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct MpvRenderContext {
    _private: [u8; 0],
}

const MPV_FORMAT_STRING: c_int = 1;
const MPV_FORMAT_FLAG: c_int = 3;
const MPV_FORMAT_INT64: c_int = 4;
const MPV_FORMAT_DOUBLE: c_int = 5;

const MPV_EVENT_NONE: c_int = 0;
const MPV_EVENT_SHUTDOWN: c_int = 1;
const MPV_EVENT_LOG_MESSAGE: c_int = 2;
const MPV_EVENT_END_FILE: c_int = 7;
const MPV_EVENT_FILE_LOADED: c_int = 8;
const MPV_EVENT_VIDEO_RECONFIG: c_int = 17;
const MPV_EVENT_PLAYBACK_RESTART: c_int = 21;
const MPV_EVENT_PROPERTY_CHANGE: c_int = 22;

#[repr(C)]
struct MpvEventLogMessage {
    prefix: *const c_char,
    level: *const c_char,
    text: *const c_char,
    log_level: c_int,
}

const MPV_END_FILE_REASON_ERROR: c_int = 4;

const MPV_RENDER_PARAM_INVALID: c_int = 0;
const MPV_RENDER_PARAM_API_TYPE: c_int = 1;
const MPV_RENDER_PARAM_OPENGL_INIT_PARAMS: c_int = 2;
const MPV_RENDER_PARAM_OPENGL_FBO: c_int = 3;
const MPV_RENDER_PARAM_FLIP_Y: c_int = 4;
const MPV_RENDER_PARAM_ADVANCED_CONTROL: c_int = 10;
const MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME: c_int = 12;

const MPV_RENDER_UPDATE_FRAME: u64 = 1 << 0;

const OBS_WIDTH: u64 = 1;
const OBS_HEIGHT: u64 = 2;
const OBS_HWDEC: u64 = 3;

#[repr(C)]
struct MpvEvent {
    event_id: c_int,
    error: c_int,
    reply_userdata: u64,
    data: *mut c_void,
}

#[repr(C)]
struct MpvEventProperty {
    name: *const c_char,
    format: c_int,
    data: *mut c_void,
}

#[repr(C)]
struct MpvEventEndFile {
    reason: c_int,
    error: c_int,
    playlist_entry_id: i64,
}

#[repr(C)]
struct MpvRenderParam {
    kind: c_int,
    data: *mut c_void,
}

#[repr(C)]
struct MpvOpenGlInitParams {
    get_proc_address: Option<unsafe extern "C" fn(ctx: *mut c_void, name: *const c_char) -> *mut c_void>,
    get_proc_address_ctx: *mut c_void,
}

#[repr(C)]
struct MpvOpenGlFbo {
    fbo: c_int,
    w: c_int,
    h: c_int,
    internal_format: c_int,
}

type RenderUpdateFn = unsafe extern "C" fn(cb_ctx: *mut c_void);

#[allow(dead_code)]
struct Api {
    create: unsafe extern "C" fn() -> *mut MpvHandle,
    initialize: unsafe extern "C" fn(*mut MpvHandle) -> c_int,
    terminate_destroy: unsafe extern "C" fn(*mut MpvHandle),
    set_option_string: unsafe extern "C" fn(*mut MpvHandle, *const c_char, *const c_char) -> c_int,
    set_property: unsafe extern "C" fn(*mut MpvHandle, *const c_char, c_int, *mut c_void) -> c_int,
    get_property: unsafe extern "C" fn(*mut MpvHandle, *const c_char, c_int, *mut c_void) -> c_int,
    observe_property: unsafe extern "C" fn(*mut MpvHandle, u64, *const c_char, c_int) -> c_int,
    request_log_messages: unsafe extern "C" fn(*mut MpvHandle, *const c_char) -> c_int,
    command: unsafe extern "C" fn(*mut MpvHandle, *const *const c_char) -> c_int,
    command_async: unsafe extern "C" fn(*mut MpvHandle, u64, *const *const c_char) -> c_int,
    wait_event: unsafe extern "C" fn(*mut MpvHandle, c_double) -> *mut MpvEvent,
    wakeup: unsafe extern "C" fn(*mut MpvHandle),
    free: unsafe extern "C" fn(*mut c_void),
    error_string: unsafe extern "C" fn(c_int) -> *const c_char,
    render_context_create: unsafe extern "C" fn(*mut *mut MpvRenderContext, *mut MpvHandle, *mut MpvRenderParam) -> c_int,
    render_context_set_update_callback: unsafe extern "C" fn(*mut MpvRenderContext, Option<RenderUpdateFn>, *mut c_void),
    render_context_update: unsafe extern "C" fn(*mut MpvRenderContext) -> u64,
    render_context_render: unsafe extern "C" fn(*mut MpvRenderContext, *mut MpvRenderParam) -> c_int,
    render_context_report_swap: unsafe extern "C" fn(*mut MpvRenderContext),
    render_context_free: unsafe extern "C" fn(*mut MpvRenderContext),
}

// Safety: libmpv API entry points are immutable function pointers loaded once.
unsafe impl Send for Api {}
unsafe impl Sync for Api {}

#[cfg(windows)]
fn load_api() -> Option<Api> {
    use std::os::windows::ffi::OsStrExt;
    use windows::Win32::Foundation::{FreeLibrary, HMODULE};
    use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
    use windows::core::{PCSTR, PCWSTR};

    fn load_dll(path: &std::ffi::OsStr) -> Option<HMODULE> {
        let wide: Vec<u16> = path.encode_wide().chain(std::iter::once(0)).collect();
        // SAFETY: `wide` is NUL-terminated.
        unsafe { LoadLibraryW(PCWSTR(wide.as_ptr())).ok() }
    }

    let mut module = None;
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let beside = dir.join("libmpv-2.dll");
        if beside.is_file() {
            module = load_dll(beside.as_os_str());
        }
    }
    if module.is_none() {
        module = load_dll(std::ffi::OsStr::new("libmpv-2.dll"));
    }
    let module = module?;

    macro_rules! sym {
        ($name:literal) => {{
            let ptr = unsafe { GetProcAddress(module, PCSTR(concat!($name, "\0").as_ptr())) };
            match ptr {
                Some(f) => unsafe { std::mem::transmute_copy(&f) },
                None => {
                    log::warn!("libmpv-2.dll missing symbol {}", $name);
                    unsafe {
                        let _ = FreeLibrary(module);
                    }
                    return None;
                }
            }
        }};
    }

    let api = Api {
        create: sym!("mpv_create"),
        initialize: sym!("mpv_initialize"),
        terminate_destroy: sym!("mpv_terminate_destroy"),
        set_option_string: sym!("mpv_set_option_string"),
        set_property: sym!("mpv_set_property"),
        get_property: sym!("mpv_get_property"),
        observe_property: sym!("mpv_observe_property"),
        request_log_messages: sym!("mpv_request_log_messages"),
        command: sym!("mpv_command"),
        command_async: sym!("mpv_command_async"),
        wait_event: sym!("mpv_wait_event"),
        wakeup: sym!("mpv_wakeup"),
        free: sym!("mpv_free"),
        error_string: sym!("mpv_error_string"),
        render_context_create: sym!("mpv_render_context_create"),
        render_context_set_update_callback: sym!("mpv_render_context_set_update_callback"),
        render_context_update: sym!("mpv_render_context_update"),
        render_context_render: sym!("mpv_render_context_render"),
        render_context_report_swap: sym!("mpv_render_context_report_swap"),
        render_context_free: sym!("mpv_render_context_free"),
    };
    log::info!("mpv: loaded libmpv-2.dll for GPU video playback");
    Some(api)
}

#[cfg(not(windows))]
fn load_api() -> Option<Api> {
    None
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(load_api).as_ref()
}

/// Whether `libmpv-2.dll` is present and loadable on this system.
pub fn available() -> bool {
    api().is_some()
}

/// Whether mpv GPU rendering should be used right now (DLL loaded and running on OpenGL).
pub fn active() -> bool {
    available() && crate::renderer::active() == crate::renderer::Renderer::OpenGl
}

fn err_str(api: &Api, code: c_int) -> String {
    // SAFETY: `mpv_error_string` returns a static NUL-terminated string.
    unsafe {
        let p = (api.error_string)(code);
        if p.is_null() { format!("mpv error {code}") } else { CStr::from_ptr(p).to_string_lossy().into_owned() }
    }
}

// ---------------------------------------------------------------------------- OpenGL lookup

#[cfg(windows)]
unsafe extern "C" fn get_gl_proc_address(_ctx: *mut c_void, name: *const c_char) -> *mut c_void {
    use windows::Win32::Foundation::HMODULE;
    use windows::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress};
    use windows::core::{PCSTR, w};

    #[link(name = "opengl32")]
    unsafe extern "system" {
        fn wglGetProcAddress(lpsz_proc: *const c_char) -> *mut c_void;
    }

    if name.is_null() {
        return ptr::null_mut();
    }
    // SAFETY: `name` is a valid C string supplied by libmpv.
    unsafe {
        let p = wglGetProcAddress(name);
        // Windows returns 0, 1, 2, 3, or -1 for OpenGL 1.1 core functions that live in opengl32.dll.
        let addr = p as usize;
        if addr != 0 && addr != 1 && addr != 2 && addr != 3 && addr != usize::MAX {
            return p;
        }
        static OGL: OnceLock<usize> = OnceLock::new();
        let h = *OGL.get_or_init(|| GetModuleHandleW(w!("opengl32.dll")).map_or(0, |m| m.0 as usize));
        if h == 0 {
            return ptr::null_mut();
        }
        GetProcAddress(HMODULE(h as *mut c_void), PCSTR(name.cast::<u8>())).map_or(ptr::null_mut(), |f| f as *mut c_void)
    }
}

#[cfg(not(windows))]
unsafe extern "C" fn get_gl_proc_address(_ctx: *mut c_void, _name: *const c_char) -> *mut c_void {
    ptr::null_mut()
}

// ---------------------------------------------------------------------------- Handle

struct Handle {
    ptr: *mut MpvHandle,
}

// SAFETY: libmpv client handles are explicitly documented as thread-safe.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Handle {
    fn set_option(&self, key: &str, val: &str) -> c_int {
        let Some(api) = api() else { return -1 };
        let (Ok(k), Ok(v)) = (CString::new(key), CString::new(val)) else { return -1 };
        // SAFETY: `self.ptr` is valid until Drop; CStrings are NUL-terminated.
        unsafe { (api.set_option_string)(self.ptr, k.as_ptr(), v.as_ptr()) }
    }

    fn set_flag(&self, key: &str, val: bool) -> c_int {
        let Some(api) = api() else { return -1 };
        let Ok(k) = CString::new(key) else { return -1 };
        let mut f: c_int = if val { 1 } else { 0 };
        unsafe { (api.set_property)(self.ptr, k.as_ptr(), MPV_FORMAT_FLAG, (&mut f as *mut c_int).cast()) }
    }

    fn set_double(&self, key: &str, val: f64) -> c_int {
        let Some(api) = api() else { return -1 };
        let Ok(k) = CString::new(key) else { return -1 };
        let mut v: c_double = val;
        unsafe { (api.set_property)(self.ptr, k.as_ptr(), MPV_FORMAT_DOUBLE, (&mut v as *mut c_double).cast()) }
    }

    fn get_double(&self, key: &str) -> Option<f64> {
        let api = api()?;
        let k = CString::new(key).ok()?;
        let mut v: c_double = 0.0;
        let r = unsafe { (api.get_property)(self.ptr, k.as_ptr(), MPV_FORMAT_DOUBLE, (&mut v as *mut c_double).cast()) };
        (r >= 0 && v.is_finite()).then_some(v)
    }

    fn get_flag(&self, key: &str) -> Option<bool> {
        let api = api()?;
        let k = CString::new(key).ok()?;
        let mut f: c_int = 0;
        let r = unsafe { (api.get_property)(self.ptr, k.as_ptr(), MPV_FORMAT_FLAG, (&mut f as *mut c_int).cast()) };
        (r >= 0).then_some(f != 0)
    }

    fn observe(&self, id: u64, name: &str, format: c_int) {
        let Some(api) = api() else { return };
        let Ok(k) = CString::new(name) else { return };
        unsafe {
            (api.observe_property)(self.ptr, id, k.as_ptr(), format);
        }
    }

    fn command_async(&self, id: u64, args: &[&str]) -> c_int {
        let Some(api) = api() else { return -1 };
        let Ok(cargs) = args.iter().map(|s| CString::new(*s)).collect::<Result<Vec<_>, _>>() else { return -1 };
        let mut ptrs: Vec<*const c_char> = cargs.iter().map(|c| c.as_ptr()).collect();
        ptrs.push(ptr::null());
        unsafe { (api.command_async)(self.ptr, id, ptrs.as_ptr()) }
    }

    fn wakeup(&self) {
        if let Some(api) = api() {
            unsafe {
                (api.wakeup)(self.ptr);
            }
        }
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        if let Some(api) = api() {
            unsafe {
                (api.terminate_destroy)(self.ptr);
            }
        }
    }
}

// ---------------------------------------------------------------------------- Update callback

struct Notify {
    needs_frame: AtomicBool,
    ctx: Mutex<Option<egui::Context>>,
}

unsafe extern "C" fn on_mpv_render_update(cb_ctx: *mut c_void) {
    if cb_ctx.is_null() {
        return;
    }
    // SAFETY: `cb_ctx` points to a leaked `Weak<Notify>` owned by `GlState`, cleared before free.
    unsafe {
        let weak = &*(cb_ctx as *const Weak<Notify>);
        if let Some(n) = weak.upgrade() {
            n.needs_frame.store(true, Ordering::Release);
            if let Ok(guard) = n.ctx.try_lock()
                && let Some(ctx) = guard.as_ref()
            {
                ctx.request_repaint();
            }
        }
    }
}

// ---------------------------------------------------------------------------- GL Quad shader

const QUAD_VERT: &str = r#"
#ifdef NEW_SHADER_INTERFACE
out vec2 v_uv;
out vec2 v_local;
#else
varying vec2 v_uv;
varying vec2 v_local;
#endif
uniform vec4 u_rect; // x0, y0, x1, y1 in NDC (-1..1)
uniform vec4 u_uv;   // u0, v0, u1, v1
uniform vec2 u_size; // logical/pixel size of quad
void main() {
    vec2 p = vec2(float(gl_VertexID == 1 || gl_VertexID == 2), float(gl_VertexID >= 2));
    vec2 ndc = mix(u_rect.xy, u_rect.zw, p);
    gl_Position = vec4(ndc, 0.0, 1.0);
    // p.y=0 is bottom in GL NDC, which corresponds to v1 (bottom of egui UV).
    v_uv = vec2(mix(u_uv.x, u_uv.z, p.x), mix(u_uv.w, u_uv.y, p.y));
    v_local = p * u_size;
}
"#;

const QUAD_FRAG: &str = r#"
#ifdef NEW_SHADER_INTERFACE
in vec2 v_uv;
in vec2 v_local;
out vec4 frag_color;
#else
varying vec2 v_uv;
varying vec2 v_local;
#endif
uniform sampler2D u_tex;
uniform vec2 u_size;
uniform float u_radius;
void main() {
    vec4 col = texture2D(u_tex, v_uv);
    float alpha = 1.0;
    if (u_radius > 0.5) {
        vec2 half_sz = u_size * 0.5;
        vec2 q = abs(v_local - half_sz) - (half_sz - vec2(u_radius));
        float dist = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - u_radius;
        alpha = clamp(0.5 - dist, 0.0, 1.0);
    }
    vec4 out_col = vec4(col.rgb * alpha, alpha);
#ifdef NEW_SHADER_INTERFACE
    frag_color = out_col;
#else
    gl_FragColor = out_col;
#endif
}
"#;

struct QuadGl {
    program: glow::Program,
    vao: glow::VertexArray,
    indices: glow::Buffer,
    u_tex: Option<glow::UniformLocation>,
    u_rect: Option<glow::UniformLocation>,
    u_uv: Option<glow::UniformLocation>,
    u_size: Option<glow::UniformLocation>,
    u_radius: Option<glow::UniformLocation>,
}

impl QuadGl {
    fn new(gl: &glow::Context) -> anyhow::Result<Self> {
        let version = eframe::egui_glow::ShaderVersion::get(gl);
        let is_new = version.is_new_shader_interface();
        let header = format!("{}\n{}\n", version.version_declaration(), if is_new { "#define NEW_SHADER_INTERFACE\n#define texture2D texture" } else { "" });
        unsafe {
            let program = gl.create_program().map_err(anyhow::Error::msg)?;
            let mut shaders = Vec::new();
            for (kind, src) in [(glow::VERTEX_SHADER, QUAD_VERT), (glow::FRAGMENT_SHADER, QUAD_FRAG)] {
                let s = gl.create_shader(kind).map_err(anyhow::Error::msg)?;
                gl.shader_source(s, &format!("{header}{src}"));
                gl.compile_shader(s);
                if !gl.get_shader_compile_status(s) {
                    let msg = gl.get_shader_info_log(s);
                    gl.delete_shader(s);
                    for old in shaders {
                        gl.delete_shader(old);
                    }
                    gl.delete_program(program);
                    anyhow::bail!("mpv quad shader: {msg}");
                }
                gl.attach_shader(program, s);
                shaders.push(s);
            }
            gl.link_program(program);
            let ok = gl.get_program_link_status(program);
            let log = if ok { String::new() } else { gl.get_program_info_log(program) };
            for s in shaders {
                gl.detach_shader(program, s);
                gl.delete_shader(s);
            }
            if !ok {
                gl.delete_program(program);
                anyhow::bail!("mpv quad link: {log}");
            }
            let vao = gl.create_vertex_array().map_err(anyhow::Error::msg)?;
            gl.bind_vertex_array(Some(vao));
            let indices = gl.create_buffer().map_err(anyhow::Error::msg)?;
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(indices));
            let idx: [u16; 6] = [0, 1, 2, 0, 2, 3];
            let bytes = std::slice::from_raw_parts(idx.as_ptr().cast::<u8>(), std::mem::size_of_val(&idx));
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, bytes, glow::STATIC_DRAW);
            gl.bind_vertex_array(None);
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, None);

            Ok(Self {
                u_tex: gl.get_uniform_location(program, "u_tex"),
                u_rect: gl.get_uniform_location(program, "u_rect"),
                u_uv: gl.get_uniform_location(program, "u_uv"),
                u_size: gl.get_uniform_location(program, "u_size"),
                u_radius: gl.get_uniform_location(program, "u_radius"),
                program,
                vao,
                indices,
            })
        }
    }

    fn destroy(&self, gl: &glow::Context) {
        unsafe {
            gl.delete_buffer(self.indices);
            gl.delete_vertex_array(self.vao);
            gl.delete_program(self.program);
        }
    }
}

// ---------------------------------------------------------------------------- GL State

const THUMB_W: i32 = 64;
const THUMB_H: i32 = 36;

struct GlState {
    render_ctx: *mut MpvRenderContext,
    cb_ctx: *mut c_void,
    /// Kept alive until `mpv_render_context_free` completes on the GL thread.
    _handle: Arc<Handle>,
    fbo: glow::Framebuffer,
    tex: glow::Texture,
    tex_size: (i32, i32),
    thumb_fbo: Option<(glow::Framebuffer, glow::Texture)>,
    quad: QuadGl,
    has_drawn: bool,
    stat_since: Instant,
    stat_renders: u32,
    stat_skips: u32,
    stat_rc_err: i32,
    stat_gl_err: u32,
}

// SAFETY: `GlState` is only ever accessed on the OpenGL UI thread (inside `egui_glow`
// paint callbacks or `App::on_exit`). It must be retired through `RETIRE` on drop so
// destruction always happens on the GL thread with the context current.
unsafe impl Send for GlState {}

impl GlState {
    fn destroy_on_gl(self, gl: &glow::Context) {
        if let Some(api) = api() {
            unsafe {
                (api.render_context_set_update_callback)(self.render_ctx, None, ptr::null_mut());
                (api.render_context_free)(self.render_ctx);
                if !self.cb_ctx.is_null() {
                    drop(Box::from_raw(self.cb_ctx as *mut Weak<Notify>));
                }
            }
        }
        unsafe {
            if let Some((fb, tx)) = self.thumb_fbo {
                gl.delete_framebuffer(fb);
                gl.delete_texture(tx);
            }
            gl.delete_framebuffer(self.fbo);
            gl.delete_texture(self.tex);
        }
        self.quad.destroy(gl);
    }

    fn ensure_size(&mut self, gl: &glow::Context, w: i32, h: i32) {
        let w = w.max(1);
        let h = h.max(1);
        if self.tex_size == (w, h) {
            return;
        }
        unsafe {
            let prev_fb = gl.get_parameter_framebuffer(glow::FRAMEBUFFER_BINDING);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.tex));
            gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, w, h, 0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(None));
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.fbo));
            gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(self.tex), 0);
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            if status != glow::FRAMEBUFFER_COMPLETE {
                log::warn!("mpv: FBO incomplete for {w}x{h}: 0x{status:x}");
            } else {
                log::info!("mpv: FBO ready {w}x{h}");
            }
            gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fb);
            gl.bind_texture(glow::TEXTURE_2D, None);
            self.tex_size = (w, h);
        }
    }

    fn read_thumb(&mut self, gl: &glow::Context) -> Option<egui::ColorImage> {
        let (fb, tx) = match self.thumb_fbo {
            Some(pair) => pair,
            None => unsafe {
                let fb = gl.create_framebuffer().ok()?;
                let tx = gl.create_texture().ok()?;
                gl.bind_texture(glow::TEXTURE_2D, Some(tx));
                gl.tex_image_2d(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, THUMB_W, THUMB_H, 0, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(None));
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR as i32);
                gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, glow::LINEAR as i32);
                gl.bind_framebuffer(glow::FRAMEBUFFER, Some(fb));
                gl.framebuffer_texture_2d(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::TEXTURE_2D, Some(tx), 0);
                gl.bind_texture(glow::TEXTURE_2D, None);
                self.thumb_fbo = Some((fb, tx));
                (fb, tx)
            },
        };
        let _ = tx;
        let (sw, sh) = self.tex_size;
        let mut buf = vec![0u8; (THUMB_W * THUMB_H * 4) as usize];
        unsafe {
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(self.fbo));
            gl.bind_framebuffer(glow::DRAW_FRAMEBUFFER, Some(fb));
            gl.blit_framebuffer(0, 0, sw, sh, 0, 0, THUMB_W, THUMB_H, glow::COLOR_BUFFER_BIT, glow::LINEAR);
            gl.bind_framebuffer(glow::READ_FRAMEBUFFER, Some(fb));
            gl.read_pixels(0, 0, THUMB_W, THUMB_H, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut buf)));
        }
        let pixels = buf.chunks_exact(4).map(|c| egui::Color32::from_rgb(c[0], c[1], c[2])).collect();
        Some(egui::ColorImage { size: [THUMB_W as usize, THUMB_H as usize], source_size: egui::vec2(THUMB_W as f32, THUMB_H as f32), pixels })
    }
}

static RETIRE: Mutex<Vec<GlState>> = Mutex::new(Vec::new());

/// Destroy any retired mpv render contexts on the OpenGL thread.
pub fn drain_retired(gl: &glow::Context) {
    let items: Vec<GlState> = {
        let mut q = RETIRE.lock().unwrap();
        if q.is_empty() {
            return;
        }
        q.drain(..).collect()
    };
    for item in items {
        item.destroy_on_gl(gl);
    }
}

// ---------------------------------------------------------------------------- Player

struct Shared {
    stop: AtomicBool,
    failed: AtomicBool,
    loaded: AtomicBool,
    has_frame: AtomicBool,
    width: AtomicU32,
    height: AtomicU32,
    thumb: Mutex<Option<egui::ColorImage>>,
    want_thumb: AtomicBool,
    last_thumb_ms: std::sync::atomic::AtomicU64,
    pending_url: Mutex<Option<String>>,
}

// ---------------------------------------------------------------------------- Local &range= proxy
//
// YouTube throttles plain HTTP GET requests (even with a `Range:` header) to ~0.2 MB/s.
// Fetching in chunked `&range=start-end` query-parameter requests — the same way Aeri's
// audio engine and Chrome MSE do — unlocks full line speed for 1080p/4K and instant seeks.

const PROXY_CHUNK: u64 = 512 * 1024; // 512 KiB chunks: snappy seeks + gentle request rate
const PROXY_PREFETCH: u64 = 6; // up to 6 concurrent chunks (~3 MiB ahead) to avoid 401 bursts
const PROXY_CACHE_MAX_CHUNKS: usize = 256; // up to 128 MiB cached in RAM

struct Upstream {
    url: String,
    user_agent: String,
    http: reqwest::Client,
}

struct ChunkCache {
    map: HashMap<u64, Bytes>,
    order: VecDeque<u64>,
}

impl ChunkCache {
    fn new() -> Self {
        Self { map: HashMap::new(), order: VecDeque::new() }
    }

    fn get(&self, idx: u64) -> Option<Bytes> {
        self.map.get(&idx).cloned()
    }

    fn put(&mut self, idx: u64, data: Bytes) {
        if self.map.contains_key(&idx) {
            return;
        }
        while self.order.len() >= PROXY_CACHE_MAX_CHUNKS {
            if let Some(old) = self.order.pop_front() {
                self.map.remove(&old);
            }
        }
        self.order.push_back(idx);
        self.map.insert(idx, data);
    }
}

struct RangeProxyState {
    upstream: Mutex<Upstream>,
    refresh: Mutex<crate::video::Refresh>,
    refreshing: tokio::sync::Mutex<Option<Instant>>,
    stream_meta: (u32, Option<u64>),
    total_size: u64,
    content_type: &'static str,
    cache: Mutex<ChunkCache>,
    inflight: Mutex<HashMap<u64, Arc<tokio::sync::Notify>>>,
    want_gen: AtomicU64,
    stop: Arc<AtomicBool>,
    bytes_dl: AtomicU64,
    time_ms_dl: AtomicU64,
    dl_since_ms: AtomicU64,
}

impl RangeProxyState {
    fn total_chunks(&self) -> u64 {
        self.total_size.div_ceil(PROXY_CHUNK)
    }

    fn avg_speed_mbps(&self) -> f64 {
        let bytes = self.bytes_dl.swap(0, Ordering::Relaxed) as f64;
        let now_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        let prev = self.dl_since_ms.swap(now_ms, Ordering::Relaxed);
        let elapsed_s = if prev == 0 { 1.0 } else { (now_ms.saturating_sub(prev) as f64 / 1000.0).max(0.1) };
        if bytes <= 0.0 { 0.0 } else { (bytes / (1024.0 * 1024.0)) / elapsed_s }
    }

    /// Refresh the YouTube stream URL after HTTP 401/403 (deduplicated across parallel chunks).
    async fn refresh_upstream(&self, refused_url: &str) -> bool {
        let mut last = self.refreshing.lock().await;
        if let Some(at) = *last
            && at.elapsed() < Duration::from_secs(2)
        {
            return self.upstream.lock().unwrap().url != refused_url;
        }
        if self.stop.load(Ordering::Relaxed) {
            return false;
        }
        log::info!("mpv proxy: refreshing stream URL after 401/403");
        let task = (self.refresh.lock().unwrap())(refused_url);
        let res = tokio::time::timeout(Duration::from_secs(12), task).await;
        *last = Some(Instant::now());
        match res {
            Ok(Ok(Ok((http, fresh)))) if (fresh.itag, fresh.size) == self.stream_meta => {
                *self.upstream.lock().unwrap() = Upstream { url: fresh.url, user_agent: fresh.user_agent, http };
                log::info!("mpv proxy: URL refreshed successfully");
                true
            }
            Ok(Ok(Ok(_))) => {
                log::warn!("mpv proxy: refresh returned a different file");
                false
            }
            Ok(Ok(Err(e))) => {
                log::warn!("mpv proxy: refresh failed: {e:#}");
                false
            }
            Ok(Err(e)) => {
                log::warn!("mpv proxy: refresh task failed: {e:#}");
                false
            }
            Err(_) => {
                log::warn!("mpv proxy: refresh timed out");
                false
            }
        }
    }

    /// Ensure chunks `from..from+PROXY_PREFETCH` are downloading in parallel.
    fn schedule_prefetch(self: &Arc<Self>, from: u64, epoch: u64) {
        let end = (from + PROXY_PREFETCH).min(self.total_chunks());
        for idx in from..end {
            if self.cache.lock().unwrap().get(idx).is_some() {
                continue;
            }
            let notify = {
                let mut map = self.inflight.lock().unwrap();
                if map.contains_key(&idx) {
                    continue;
                }
                let n = Arc::new(tokio::sync::Notify::new());
                map.insert(idx, n.clone());
                n
            };
            let st = self.clone();
            tokio::spawn(async move {
                let _ = st.download_chunk_bg(idx, epoch).await;
                st.inflight.lock().unwrap().remove(&idx);
                notify.notify_waiters();
            });
        }
    }

    async fn download_chunk_bg(&self, idx: u64, epoch: u64) -> anyhow::Result<()> {
        let chunk_start = idx * PROXY_CHUNK;
        if chunk_start >= self.total_size {
            return Ok(());
        }
        let chunk_end = (chunk_start + PROXY_CHUNK - 1).min(self.total_size - 1);
        let expect = (chunk_end - chunk_start + 1) as usize;
        for attempt in 0..2 {
            if self.stop.load(Ordering::Relaxed) || self.want_gen.load(Ordering::Relaxed) != epoch {
                return Ok(());
            }
            let (base, ua, http) = {
                let u = self.upstream.lock().unwrap();
                (u.url.clone(), u.user_agent.clone(), u.http.clone())
            };
            let req_url = format!("{base}&range={chunk_start}-{chunk_end}");
            let mut req = http.get(&req_url).timeout(Duration::from_secs(20));
            if !ua.is_empty() {
                req = req.header("User-Agent", &ua);
            }
            let mut resp = match req.send().await {
                Ok(r) if r.status().is_success() => r,
                Ok(r) if matches!(r.status().as_u16(), 401 | 403) && attempt == 0 => {
                    if self.refresh_upstream(&base).await {
                        continue;
                    }
                    log::warn!("mpv proxy: prefetch HTTP {} chunk {idx}", r.status());
                    anyhow::bail!("HTTP {}", r.status());
                }
                Ok(r) => {
                    log::warn!("mpv proxy: prefetch HTTP {} chunk {idx}", r.status());
                    anyhow::bail!("HTTP {}", r.status());
                }
                Err(e) => {
                    let e = e.without_url();
                    if attempt == 0
                        && (e.is_connect() || e.is_timeout())
                        && let Some(alt) = crate::stream::second_host(&base)
                    {
                        log::warn!("mpv proxy: switching to second googlevideo host");
                        self.upstream.lock().unwrap().url = alt;
                        continue;
                    }
                    return Err(e.into());
                }
            };
            let mut buf = Vec::with_capacity(expect);
            while let Some(part) = resp.chunk().await.map_err(reqwest::Error::without_url)? {
                if self.stop.load(Ordering::Relaxed) || self.want_gen.load(Ordering::Relaxed) != epoch {
                    return Ok(());
                }
                buf.extend_from_slice(&part);
                self.bytes_dl.fetch_add(part.len() as u64, Ordering::Relaxed);
            }
            if buf.len() == expect {
                self.cache.lock().unwrap().put(idx, Bytes::from(buf));
                return Ok(());
            }
        }
        Ok(())
    }
}

struct RangeProxy {
    local_url: String,
    state: Arc<RangeProxyState>,
    stop: Arc<AtomicBool>,
}

impl RangeProxy {
    fn start(stream: &VideoStream, refresh: crate::video::Refresh) -> Result<Self, crate::video::Refresh> {
        let Some(total_size) = stream.size.filter(|&n| n > 0) else { return Err(refresh) };
        let Ok(listener) = std::net::TcpListener::bind("127.0.0.1:0") else { return Err(refresh) };
        let Ok(addr) = listener.local_addr() else { return Err(refresh) };
        if listener.set_nonblocking(true).is_err() {
            return Err(refresh);
        }
        let port = addr.port();

        let content_type = if stream.url.contains("mime=video%2Fmp4") || stream.url.contains("mime=video/mp4") {
            "video/mp4"
        } else {
            "video/webm"
        };
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(RangeProxyState {
            upstream: Mutex::new(Upstream { url: stream.url.clone(), user_agent: stream.user_agent.clone(), http: crate::proxy::http_alone() }),
            refresh: Mutex::new(refresh),
            refreshing: tokio::sync::Mutex::new(None),
            stream_meta: (stream.itag, stream.size),
            total_size,
            content_type,
            cache: Mutex::new(ChunkCache::new()),
            inflight: Mutex::new(HashMap::new()),
            want_gen: AtomicU64::new(0),
            stop: stop.clone(),
            bytes_dl: AtomicU64::new(0),
            time_ms_dl: AtomicU64::new(0),
            dl_since_ms: AtomicU64::new(0),
        });
        let st_bg = state.clone();
        let stop_bg = stop.clone();
        let spawned = std::thread::Builder::new()
            .name("mpv-proxy".into())
            .spawn(move || {
                let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else {
                    return;
                };
                rt.block_on(async move {
                    let listener = match tokio::net::TcpListener::from_std(listener) {
                        Ok(l) => l,
                        Err(e) => {
                            log::warn!("mpv proxy: from_std failed: {e:#}");
                            return;
                        }
                    };
                    loop {
                        if stop_bg.load(Ordering::Relaxed) {
                            break;
                        }
                        match tokio::time::timeout(Duration::from_millis(200), listener.accept()).await {
                            Ok(Ok((sock, _))) => {
                                let _ = sock.set_nodelay(true);
                                let st = st_bg.clone();
                                tokio::spawn(async move {
                                    if let Err(e) = serve_conn(sock, st).await {
                                        let s = format!("{e:#}");
                                        // Normal when mpv drops an old socket during a seek.
                                        if !s.contains("10053") && !s.contains("10054") && !s.contains("broken pipe") && !s.contains("reset") {
                                            log::warn!("mpv proxy conn: {s}");
                                        }
                                    }
                                });
                            }
                            Ok(Err(e)) => {
                                log::warn!("mpv proxy accept: {e:#}");
                                break;
                            }
                            Err(_) => {}
                        }
                    }
                });
            });
        if spawned.is_err() {
            let Ok(st) = Arc::try_unwrap(state) else { panic!("no clones yet") };
            return Err(st.refresh.into_inner().unwrap());
        }

        log::info!("mpv proxy: listening on 127.0.0.1:{port} ({} bytes, {content_type})", total_size);
        Ok(Self { local_url: format!("http://127.0.0.1:{port}/video"), state, stop })
    }
}

impl Drop for RangeProxy {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

async fn serve_conn(mut sock: tokio::net::TcpStream, st: Arc<RangeProxyState>) -> anyhow::Result<()> {
    let mut head = Vec::with_capacity(1024);
    let mut tmp = [0u8; 1024];
    loop {
        let n = sock.read(&mut tmp).await?;
        if n == 0 {
            return Ok(());
        }
        head.extend_from_slice(&tmp[..n]);
        if head.windows(4).any(|w| w == b"\r\n\r\n") || head.len() > 8192 {
            break;
        }
    }
    let text = String::from_utf8_lossy(&head);
    let first_line = text.lines().next().unwrap_or("");
    let is_head = first_line.starts_with("HEAD ");
    let range_hdr = text
        .lines()
        .find_map(|l| l.strip_prefix("Range:").or_else(|| l.strip_prefix("range:")))
        .map(str::trim);
    log::info!("mpv proxy: {} range={range_hdr:?}", first_line.trim());

    let total = st.total_size;
    let (status, start, end) = if let Some(spec) = range_hdr.and_then(|v| v.strip_prefix("bytes=")) {
        let spec = spec.split(',').next().unwrap_or("").trim();
        let (a, b) = spec.split_once('-').unwrap_or((spec, ""));
        let s = a.parse::<u64>().unwrap_or(0).min(total.saturating_sub(1));
        let e = if b.is_empty() { total - 1 } else { b.parse::<u64>().unwrap_or(total - 1).min(total - 1) };
        ("206 Partial Content", s, e.max(s))
    } else {
        ("200 OK", 0, total - 1)
    };
    let len = end - start + 1;
    let resp = if status.starts_with("206") {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
            st.content_type
        )
    } else {
        format!(
            "HTTP/1.1 {status}\r\nContent-Type: {}\r\nAccept-Ranges: bytes\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n",
            st.content_type
        )
    };
    sock.write_all(resp.as_bytes()).await?;
    if is_head {
        return Ok(());
    }

    let my_gen = st.want_gen.fetch_add(1, Ordering::Relaxed) + 1;
    let mut pos = start;
    while pos <= end && !st.stop.load(Ordering::Relaxed) {
        let idx = pos / PROXY_CHUNK;
        let chunk_start = idx * PROXY_CHUNK;
        let chunk_end = (chunk_start + PROXY_CHUNK - 1).min(st.total_size - 1);
        let off = (pos - chunk_start) as usize;
        let max_take = (end - pos + 1) as usize;

        // Fast path: already in RAM cache -> write immediately and kick off prefetch.
        let cached = st.cache.lock().unwrap().get(idx);
        if let Some(hit) = cached {
            st.schedule_prefetch(idx + 1, my_gen);
            let take = max_take.min(hit.len().saturating_sub(off));
            if take == 0 {
                break;
            }
            sock.write_all(&hit[off..off + take]).await?;
            pos += take as u64;
            continue;
        }

        // If a prefetch task is already fetching this chunk, wait for it instead of duplicating.
        let wait_notify = st.inflight.lock().unwrap().get(&idx).cloned();
        if let Some(n) = wait_notify {
            st.schedule_prefetch(idx + 1, my_gen);
            let _ = tokio::time::timeout(Duration::from_secs(10), n.notified()).await;
            let hit = st.cache.lock().unwrap().get(idx);
            if let Some(hit) = hit {
                let take = max_take.min(hit.len().saturating_sub(off));
                if take == 0 {
                    break;
                }
                sock.write_all(&hit[off..off + take]).await?;
                pos += take as u64;
                continue;
            }
        }

        // Stream the needed chunk FIRST before firing background prefetch so the seek
        // frame isn't starved by ahead-of-playhead downloads. Auto-refresh URL on 401/403.
        let t0 = Instant::now();
        let mut resp_opt = None;
        for attempt in 0..2 {
            let (base, ua, http) = {
                let u = st.upstream.lock().unwrap();
                (u.url.clone(), u.user_agent.clone(), u.http.clone())
            };
            let req_url = format!("{base}&range={chunk_start}-{chunk_end}");
            let mut req = http.get(&req_url).timeout(Duration::from_secs(20));
            if !ua.is_empty() {
                req = req.header("User-Agent", &ua);
            }
            match req.send().await {
                Ok(r) if r.status().is_success() => {
                    resp_opt = Some(r);
                    break;
                }
                Ok(r) if matches!(r.status().as_u16(), 401 | 403) && attempt == 0 => {
                    if st.refresh_upstream(&base).await {
                        continue;
                    }
                    anyhow::bail!("HTTP {} for chunk {idx} ({chunk_start}-{chunk_end})", r.status());
                }
                Ok(r) => {
                    anyhow::bail!("HTTP {} for chunk {idx} ({chunk_start}-{chunk_end})", r.status());
                }
                Err(e) => {
                    let e = e.without_url();
                    if attempt == 0
                        && (e.is_connect() || e.is_timeout())
                        && let Some(alt) = crate::stream::second_host(&base)
                    {
                        log::warn!("mpv proxy: switching to second googlevideo host");
                        st.upstream.lock().unwrap().url = alt;
                        continue;
                    }
                    return Err(e.into());
                }
            }
        }
        let Some(mut resp) = resp_opt else {
            anyhow::bail!("no response for chunk {idx}");
        };
        let ttfb = t0.elapsed().as_millis();
        // Now that the active chunk has its connection open, start parallel prefetch ahead.
        st.schedule_prefetch(idx + 1, my_gen);
        let expect = (chunk_end - chunk_start + 1) as usize;
        let mut buf = Vec::with_capacity(expect);
        let mut sent_from_chunk = 0usize;
        while let Some(part) = resp.chunk().await.map_err(reqwest::Error::without_url)? {
            if st.stop.load(Ordering::Relaxed) {
                return Ok(());
            }
            let prev_len = buf.len();
            buf.extend_from_slice(&part);
            let new_len = buf.len();
            let send_from = off + sent_from_chunk;
            if new_len > send_from && sent_from_chunk < max_take {
                let send_to = new_len.min(send_from + (max_take - sent_from_chunk));
                if send_from >= prev_len || send_to > send_from {
                    sock.write_all(&buf[send_from..send_to]).await?;
                    let wrote = send_to - send_from;
                    sent_from_chunk += wrote;
                    pos += wrote as u64;
                }
            }
            st.bytes_dl.fetch_add(part.len() as u64, Ordering::Relaxed);
        }
        let ms = t0.elapsed().as_millis().max(1) as u64;
        st.time_ms_dl.fetch_add(ms, Ordering::Relaxed);
        let mbps = (buf.len() as f64 / (1024.0 * 1024.0)) / (ms as f64 / 1000.0);
        if idx < 2 {
            log::debug!("mpv proxy: chunk {idx} ({}B) ttfb={ttfb}ms total={ms}ms spd={mbps:.2}MB/s", buf.len());
        }
        if buf.len() == expect {
            st.cache.lock().unwrap().put(idx, Bytes::from(buf));
        } else if sent_from_chunk == 0 {
            anyhow::bail!("short chunk {idx}: {} of {expect}", buf.len());
        }
    }
    Ok(())
}

/// GPU-decoded video player backed by `libmpv-2.dll`.
pub struct MpvPlayer {
    handle: Arc<Handle>,
    shared: Arc<Shared>,
    notify: Arc<Notify>,
    gl: Arc<Mutex<Option<GlState>>>,
    init_failed: Arc<AtomicBool>,
    fallback_height: u32,
    proxy: Option<RangeProxy>,
}

impl MpvPlayer {
    pub fn start(stream: &VideoStream, status: Arc<AudioStatus>, refresh: crate::video::Refresh) -> Result<Self, crate::video::Refresh> {
        let Some(api) = api() else { return Err(refresh) };
        if !active() {
            return Err(refresh);
        }
        // SAFETY: `mpv_create` returns a newly allocated handle or null.
        let ptr = unsafe { (api.create)() };
        if ptr.is_null() {
            log::warn!("mpv: mpv_create returned null");
            return Err(refresh);
        }
        let handle = Arc::new(Handle { ptr });

        let initial_pos = status.position_smooth().as_secs_f64();
        let initial_playing = status.is_playing();

        // Core silent video-only GPU setup.
        handle.set_option("vo", "libmpv");
        handle.set_option("ao", "null");
        handle.set_option("audio", "no");
        handle.set_option("sub", "no");
        handle.set_option("osc", "no");
        handle.set_option("osd-level", "0");
        handle.set_option("load-scripts", "no");
        handle.set_option("terminal", "no");
        handle.set_option("force-window", "no");
        handle.set_option("idle", "yes");
        handle.set_option("keep-open", "yes");
        handle.set_option("msg-level", "all=warn");
        // Hardware decode with safe copy-back: works natively on Windows OpenGL without ANGLE
        // and uses D3D11VA / DXVA2 / NVDEC for H.264, VP9, and AV1 up to 4K 60fps.
        handle.set_option("hwdec", "auto-copy-safe");
        handle.set_option("hwdec-codecs", "all");

        // Browser-style ~30 s readahead window so YouTube doesn't hit 20-25 MB burst 401s.
        handle.set_option("cache", "yes");
        handle.set_option("demuxer-max-bytes", "96MiB");
        handle.set_option("demuxer-max-back-bytes", "64MiB");
        handle.set_option("demuxer-readahead-secs", "30");
        handle.set_option("cache-secs", "30");
        handle.set_option("cache-pause-initial", "no");
        handle.set_option("cache-pause-wait", "0.5");
        handle.set_option("hr-seek", "yes");
        handle.set_option("hr-seek-framedrop", "yes");
        handle.set_option("network-timeout", "30");
        handle.set_option("ytdl", "no");
        handle.set_option("video-sync", "desync");
        handle.set_option("video-timing-offset", "0");
        handle.set_option("framedrop", "vo");
        handle.set_option("pause", if initial_playing { "no" } else { "yes" });
        if initial_pos > 0.5 {
            handle.set_option("start", &format!("{initial_pos:.3}"));
        }
        if stream.size.is_none_or(|n| n == 0) {
            handle.set_option("stream-lavf-o", "reconnect=1,reconnect_streamed=1,reconnect_delay_max=2,multiple_requests=1");
            if !stream.user_agent.is_empty() {
                handle.set_option("user-agent", &stream.user_agent);
            }
            if let Some(p) = crate::proxy::active().resolve() {
                handle.set_option("http-proxy", p.as_str());
            }
        }

        let init = unsafe { (api.initialize)(handle.ptr) };
        if init < 0 {
            log::warn!("mpv: init failed: {}", err_str(api, init));
            return Err(refresh);
        }

        // Start local chunked `&range=` proxy with 401/403 auto-refresh AFTER mpv init succeeds.
        let proxy = RangeProxy::start(stream, refresh).ok();
        let play_url = proxy.as_ref().map_or_else(|| stream.url.clone(), |p| p.local_url.clone());
        log::info!(
            "mpv: ready {}x{} itag {} from {:.1} s (proxy={}, waiting for GL context)",
            stream.width,
            stream.height,
            stream.itag,
            initial_pos,
            proxy.is_some()
        );

        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            failed: AtomicBool::new(false),
            loaded: AtomicBool::new(false),
            has_frame: AtomicBool::new(false),
            width: AtomicU32::new(stream.width),
            height: AtomicU32::new(stream.height),
            thumb: Mutex::new(None),
            want_thumb: AtomicBool::new(false),
            last_thumb_ms: std::sync::atomic::AtomicU64::new(0),
            pending_url: Mutex::new(Some(play_url)),
        });
        let notify = Arc::new(Notify { needs_frame: AtomicBool::new(false), ctx: Mutex::new(None) });

        let (h_bg, s_bg) = (handle.clone(), shared.clone());
        let proxy_state = proxy.as_ref().map(|p| p.state.clone());
        std::thread::Builder::new()
            .name("mpv-sync".into())
            .spawn(move || sync_loop(h_bg, s_bg, status, proxy_state))
            .expect("mpv-sync thread");

        Ok(Self {
            handle,
            shared,
            notify,
            gl: Arc::new(Mutex::new(None)),
            init_failed: Arc::new(AtomicBool::new(false)),
            fallback_height: stream.height,
            proxy,
        })
    }

    pub fn height(&self) -> u32 {
        match self.shared.height.load(Ordering::Relaxed) {
            0 => self.fallback_height,
            h => h,
        }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.shared.width.load(Ordering::Relaxed).max(16), self.shared.height.load(Ordering::Relaxed).max(9))
    }

    pub fn failed(&self) -> bool {
        self.shared.failed.load(Ordering::Relaxed) || self.init_failed.load(Ordering::Relaxed)
    }

    pub fn has_frame(&self) -> bool {
        self.shared.has_frame.load(Ordering::Relaxed)
    }

    /// Take the latest downscaled thumbnail readback (used only when ambient light /
    /// video backdrop / fullscreen black-bar detection asks for it).
    pub fn take_thumb(&self, want: bool) -> Option<egui::ColorImage> {
        self.shared.want_thumb.store(want, Ordering::Relaxed);
        self.shared.thumb.lock().unwrap().take()
    }

    /// Add an `egui_glow` paint callback that renders the GPU video frame straight into `rect`.
    pub fn paint(&self, ui: &egui::Ui, rect: egui::Rect, uv: egui::Rect, radius_px: f32) {
        if self.init_failed.load(Ordering::Relaxed) {
            return;
        }
        let ctx = ui.ctx().clone();
        if let Ok(mut guard) = self.notify.ctx.try_lock()
            && guard.is_none()
        {
            *guard = Some(ctx.clone());
        }
        let (gl_slot, handle, notify, shared, init_failed) = (
            self.gl.clone(),
            self.handle.clone(),
            self.notify.clone(),
            self.shared.clone(),
            self.init_failed.clone(),
        );
        let ppp = ui.ctx().pixels_per_point();
        let cb = eframe::egui_glow::CallbackFn::new(move |info, painter| {
            let gl = painter.gl();
            drain_retired(gl);
            let Some(api) = api() else { return };
            let mut slot = gl_slot.lock().unwrap();
            if slot.is_none() {
                match create_gl_state(api, gl, handle.clone(), &notify) {
                    Ok(s) => {
                        *slot = Some(s);
                        // Start loading only after `mpv_render_context_create` succeeds so
                        // `vo/libmpv` never races with a missing render context.
                        if let Some(url) = shared.pending_url.lock().unwrap().take() {
                            let rc = handle.command_async(0, &["loadfile", &url, "replace"]);
                            if rc < 0 {
                                log::warn!("mpv: loadfile failed: {}", err_str(api, rc));
                                shared.failed.store(true, Ordering::Relaxed);
                            } else {
                                log::info!("mpv: loadfile queued after GL ready");
                            }
                        }
                    }
                    Err(e) => {
                        log::warn!("mpv: GL init failed: {e:#}");
                        init_failed.store(true, Ordering::Relaxed);
                        return;
                    }
                }
            }
            let Some(state) = slot.as_mut() else { return };
            let target_fbo = painter.intermediate_fbo();
            unsafe {
                paint_gl(api, gl, state, &shared, &notify, &info, target_fbo, rect, uv, radius_px * ppp);
            }
        });
        ui.painter().add(egui::PaintCallback { rect, callback: Arc::new(cb) });
    }
}

impl Drop for MpvPlayer {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        self.handle.wakeup();
        drop(self.proxy.take());
        if let Some(state) = self.gl.lock().unwrap().take() {
            RETIRE.lock().unwrap().push(state);
        }
    }
}

fn create_gl_state(api: &Api, gl: &glow::Context, handle: Arc<Handle>, notify: &Arc<Notify>) -> anyhow::Result<GlState> {
    let quad = QuadGl::new(gl)?;
    let (fbo, tex) = unsafe {
        let fbo = gl.create_framebuffer().map_err(anyhow::Error::msg)?;
        let tex = gl.create_texture().map_err(anyhow::Error::msg)?;
        (fbo, tex)
    };
    let mut render_ctx: *mut MpvRenderContext = ptr::null_mut();
    let api_type = c"opengl";
    let mut gl_init = MpvOpenGlInitParams { get_proc_address: Some(get_gl_proc_address), get_proc_address_ctx: ptr::null_mut() };
    let mut advanced: c_int = 0;
    let mut params = [
        MpvRenderParam { kind: MPV_RENDER_PARAM_API_TYPE, data: api_type.as_ptr() as *mut c_void },
        MpvRenderParam { kind: MPV_RENDER_PARAM_OPENGL_INIT_PARAMS, data: (&mut gl_init as *mut MpvOpenGlInitParams).cast() },
        MpvRenderParam { kind: MPV_RENDER_PARAM_ADVANCED_CONTROL, data: (&mut advanced as *mut c_int).cast() },
        MpvRenderParam { kind: MPV_RENDER_PARAM_INVALID, data: ptr::null_mut() },
    ];
    let rc = unsafe { (api.render_context_create)(&mut render_ctx, handle.ptr, params.as_mut_ptr()) };
    if rc < 0 || render_ctx.is_null() {
        quad.destroy(gl);
        unsafe {
            gl.delete_framebuffer(fbo);
            gl.delete_texture(tex);
        }
        anyhow::bail!("mpv_render_context_create: {}", err_str(api, rc));
    }
    let cb_ctx = Box::into_raw(Box::new(Arc::downgrade(notify))).cast::<c_void>();
    unsafe {
        (api.render_context_set_update_callback)(render_ctx, Some(on_mpv_render_update), cb_ctx);
    }
    let mut state = GlState {
        render_ctx,
        cb_ctx,
        _handle: handle,
        fbo,
        tex,
        tex_size: (0, 0),
        thumb_fbo: None,
        quad,
        has_drawn: false,
        stat_since: Instant::now(),
        stat_renders: 0,
        stat_skips: 0,
        stat_rc_err: 0,
        stat_gl_err: 0,
    };
    state.ensure_size(gl, 1280, 720);
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
unsafe fn paint_gl(
    api: &Api,
    gl: &glow::Context,
    state: &mut GlState,
    shared: &Shared,
    notify: &Notify,
    info: &egui::PaintCallbackInfo,
    target_fbo: Option<glow::Framebuffer>,
    rect: egui::Rect,
    uv: egui::Rect,
    radius_px: f32,
) {
    let [sw, sh] = info.screen_size_px.map(|v| v as i32);
    if sw <= 0 || sh <= 0 {
        return;
    }

    // Always draw our final quad onto egui's target framebuffer (never our own offscreen FBO).
    let prev_fbo = target_fbo;
    let prev_prog = unsafe { gl.get_parameter_program(glow::CURRENT_PROGRAM) };
    let prev_vao = unsafe { gl.get_parameter_vertex_array(glow::VERTEX_ARRAY_BINDING) };
    let prev_active = unsafe { gl.get_parameter_i32(glow::ACTIVE_TEXTURE) } as u32;
    let prev_tex = unsafe { gl.get_parameter_texture(glow::TEXTURE_BINDING_2D) };
    let prev_blend = unsafe { gl.is_enabled(glow::BLEND) };
    let prev_scissor = unsafe { gl.is_enabled(glow::SCISSOR_TEST) };
    let prev_cull = unsafe { gl.is_enabled(glow::CULL_FACE) };
    let prev_depth = unsafe { gl.is_enabled(glow::DEPTH_TEST) };
    let prev_stencil = unsafe { gl.is_enabled(glow::STENCIL_TEST) };
    let mut prev_vp = [0i32; 4];
    let mut prev_sc = [0i32; 4];
    unsafe {
        gl.get_parameter_i32_slice(glow::VIEWPORT, &mut prev_vp);
        gl.get_parameter_i32_slice(glow::SCISSOR_BOX, &mut prev_sc);
    }

    // Resize FBO to match the video's native dimensions (clamped to GL_MAX_TEXTURE_SIZE).
    let max_tex = unsafe { gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) }.max(1024);
    let vw = (shared.width.load(Ordering::Relaxed) as i32).clamp(16, max_tex);
    let vh = (shared.height.load(Ordering::Relaxed) as i32).clamp(16, max_tex);
    let resized = state.tex_size != (vw, vh);
    if resized {
        state.ensure_size(gl, vw, vh);
    }

    let update_flags = unsafe { (api.render_context_update)(state.render_ctx) };
    let notified = notify.needs_frame.swap(false, Ordering::AcqRel);
    let should_render = (update_flags & MPV_RENDER_UPDATE_FRAME) != 0 || notified || !state.has_drawn || resized;
    let mut rendered_new = false;

    if should_render && shared.loaded.load(Ordering::Relaxed) {
        // libmpv expects GL defaults (scissor/blend/cull/depth/stencil disabled, full color mask).
        unsafe {
            gl.disable(glow::SCISSOR_TEST);
            gl.disable(glow::BLEND);
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            gl.color_mask(true, true, true, true);
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 4);
            gl.viewport(0, 0, vw, vh);
        }
        let mut fbo_param = MpvOpenGlFbo { fbo: state.fbo.0.get() as c_int, w: vw, h: vh, internal_format: glow::RGBA8 as c_int };
        let mut flip_y: c_int = 0;
        let mut block: c_int = 0;
        let mut params = [
            MpvRenderParam { kind: MPV_RENDER_PARAM_OPENGL_FBO, data: (&mut fbo_param as *mut MpvOpenGlFbo).cast() },
            MpvRenderParam { kind: MPV_RENDER_PARAM_FLIP_Y, data: (&mut flip_y as *mut c_int).cast() },
            MpvRenderParam { kind: MPV_RENDER_PARAM_BLOCK_FOR_TARGET_TIME, data: (&mut block as *mut c_int).cast() },
            MpvRenderParam { kind: MPV_RENDER_PARAM_INVALID, data: ptr::null_mut() },
        ];
        let rc = unsafe { (api.render_context_render)(state.render_ctx, params.as_mut_ptr()) };
        let gl_err = unsafe { gl.get_error() };
        if gl_err != glow::NO_ERROR {
            state.stat_gl_err = gl_err;
        }
        if rc >= 0 {
            state.has_drawn = true;
            rendered_new = true;
            state.stat_renders += 1;
            shared.has_frame.store(true, Ordering::Release);
            unsafe {
                (api.render_context_report_swap)(state.render_ctx);
            }
        } else {
            state.stat_rc_err = rc;
        }
    } else {
        state.stat_skips += 1;
    }

    // Optional tiny 64x36 readback (~9 KB) at most 4x/sec for glow/backdrop/black-bars.
    if rendered_new && shared.want_thumb.load(Ordering::Relaxed) {
        let now_ms = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        let last = shared.last_thumb_ms.load(Ordering::Relaxed);
        if now_ms.saturating_sub(last) >= 250 {
            shared.last_thumb_ms.store(now_ms, Ordering::Relaxed);
            if let Some(img) = state.read_thumb(gl) {
                *shared.thumb.lock().unwrap() = Some(img);
            }
        }
    }

    // Restore viewport/fbo/scissor before drawing our quad onto egui's target.
    unsafe {
        gl.bind_framebuffer(glow::FRAMEBUFFER, prev_fbo);
        gl.viewport(prev_vp[0], prev_vp[1], prev_vp[2], prev_vp[3]);
        if prev_scissor {
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(prev_sc[0], prev_sc[1], prev_sc[2], prev_sc[3]);
        } else {
            gl.disable(glow::SCISSOR_TEST);
        }
    }

    if state.has_drawn {
        let vp = info.viewport_in_pixels();
        let clip = info.clip_rect_in_pixels();
        let ppp = info.pixels_per_point;
        let px_left = rect.left() * ppp;
        let px_right = rect.right() * ppp;
        let px_top = rect.top() * ppp;
        let px_bottom = rect.bottom() * ppp;
        // Convert screen pixels (origin top-left) to GL NDC relative to egui's callback viewport.
        let x0 = (px_left - vp.left_px as f32) / (vp.width_px.max(1) as f32) * 2.0 - 1.0;
        let x1 = (px_right - vp.left_px as f32) / (vp.width_px.max(1) as f32) * 2.0 - 1.0;
        let y_top = 1.0 - (px_top - vp.top_px as f32) / (vp.height_px.max(1) as f32) * 2.0;
        let y_bot = 1.0 - (px_bottom - vp.top_px as f32) / (vp.height_px.max(1) as f32) * 2.0;

        unsafe {
            gl.disable(glow::CULL_FACE);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::STENCIL_TEST);
            gl.color_mask(true, true, true, true);
            gl.viewport(vp.left_px, vp.from_bottom_px, vp.width_px, vp.height_px);
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(clip.left_px, clip.from_bottom_px, clip.width_px, clip.height_px);
            gl.enable(glow::BLEND);
            gl.blend_func_separate(glow::ONE, glow::ONE_MINUS_SRC_ALPHA, glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            gl.use_program(Some(state.quad.program));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(state.tex));
            gl.uniform_1_i32(state.quad.u_tex.as_ref(), 0);
            gl.uniform_4_f32(state.quad.u_rect.as_ref(), x0, y_bot, x1, y_top);
            gl.uniform_4_f32(state.quad.u_uv.as_ref(), uv.left(), uv.top(), uv.right(), uv.bottom());
            gl.uniform_2_f32(state.quad.u_size.as_ref(), (px_right - px_left).max(1.0), (px_bottom - px_top).max(1.0));
            gl.uniform_1_f32(state.quad.u_radius.as_ref(), radius_px.max(0.0));
            gl.bind_vertex_array(Some(state.quad.vao));
            gl.draw_elements(glow::TRIANGLES, 6, glow::UNSIGNED_SHORT, 0);
            let gl_err = gl.get_error();
            if gl_err != glow::NO_ERROR {
                state.stat_gl_err = gl_err;
            }
        }
    }

    if state.stat_since.elapsed() >= Duration::from_secs(1) {
        let h = &state._handle;
        let mpv_pos = h.get_double("time-pos").unwrap_or(-1.0);
        let pause = h.get_flag("pause").unwrap_or(false);
        let idle = h.get_flag("core-idle").unwrap_or(false);
        let seeking = h.get_flag("seeking").unwrap_or(false);
        let cache = h.get_flag("paused-for-cache").unwrap_or(false);
        let speed = h.get_double("speed").unwrap_or(0.0);
        let drops = get_i64(api, h, "frame-drop-count").unwrap_or(-1);
        let cache_dur = h.get_double("demuxer-cache-duration").unwrap_or(0.0);
        let cache_spd = get_i64(api, h, "cache-speed").unwrap_or(0) as f64 / (1024.0 * 1024.0);
        log::debug!(
            "mpv stats: {}x{} rendered={} skipped={} pos={mpv_pos:.2} pause={pause} idle={idle} seek={seeking} cache={cache} buf={cache_dur:.1}s spd_dl={cache_spd:.2}MB/s play_spd={speed:.2} drops={drops} rc_err={} gl_err=0x{:x}",
            vw,
            vh,
            state.stat_renders,
            state.stat_skips,
            state.stat_rc_err,
            state.stat_gl_err
        );
        state.stat_since = Instant::now();
        state.stat_renders = 0;
        state.stat_skips = 0;
        state.stat_rc_err = 0;
        state.stat_gl_err = 0;
    }

    // Restore remaining GL state for egui.
    unsafe {
        gl.bind_vertex_array(prev_vao);
        gl.use_program(prev_prog);
        gl.active_texture(prev_active);
        gl.bind_texture(glow::TEXTURE_2D, prev_tex);
        gl.viewport(prev_vp[0], prev_vp[1], prev_vp[2], prev_vp[3]);
        if prev_scissor {
            gl.enable(glow::SCISSOR_TEST);
            gl.scissor(prev_sc[0], prev_sc[1], prev_sc[2], prev_sc[3]);
        } else {
            gl.disable(glow::SCISSOR_TEST);
        }
        if prev_blend {
            gl.enable(glow::BLEND);
        } else {
            gl.disable(glow::BLEND);
        }
        if prev_cull {
            gl.enable(glow::CULL_FACE);
        } else {
            gl.disable(glow::CULL_FACE);
        }
        if prev_depth {
            gl.enable(glow::DEPTH_TEST);
        } else {
            gl.disable(glow::DEPTH_TEST);
        }
        if prev_stencil {
            gl.enable(glow::STENCIL_TEST);
        } else {
            gl.disable(glow::STENCIL_TEST);
        }
    }
}

// ---------------------------------------------------------------------------- Event & Sync loop

fn sync_loop(handle: Arc<Handle>, shared: Arc<Shared>, status: Arc<AudioStatus>, proxy: Option<Arc<RangeProxyState>>) {
    let Some(api) = api() else { return };
    unsafe {
        (api.request_log_messages)(handle.ptr, c"warn".as_ptr());
    }
    handle.observe(OBS_WIDTH, "video-params/w", MPV_FORMAT_INT64);
    handle.observe(OBS_HEIGHT, "video-params/h", MPV_FORMAT_INT64);
    handle.observe(OBS_HWDEC, "hwdec-current", MPV_FORMAT_STRING);

    let mut last_seek = Instant::now() - Duration::from_secs(10);
    let mut seek_in_flight: Option<Instant> = None;
    let mut last_paused: Option<bool> = None;
    let mut last_paused_seek_target: Option<f64> = None;
    let mut last_speed: Option<f64> = None;
    let mut last_tick = Instant::now();
    let mut last_audio_pos: Option<f64> = None;
    let mut last_proxy_log = Instant::now();
    let mut logged_hwdec = false;

    while !shared.stop.load(Ordering::Relaxed) {
        // Drain pending mpv events without busy-waiting.
        let mut timeout = 0.05;
        loop {
            let ev = unsafe { (api.wait_event)(handle.ptr, timeout) };
            if ev.is_null() {
                break;
            }
            timeout = 0.0;
            let ev = unsafe { &*ev };
            match ev.event_id {
                MPV_EVENT_NONE => break,
                MPV_EVENT_SHUTDOWN => return,
                MPV_EVENT_LOG_MESSAGE if !ev.data.is_null() => {
                    let msg = unsafe { &*(ev.data as *const MpvEventLogMessage) };
                    let prefix = if msg.prefix.is_null() { "" } else { unsafe { CStr::from_ptr(msg.prefix) }.to_str().unwrap_or("") };
                    let text = if msg.text.is_null() { "" } else { unsafe { CStr::from_ptr(msg.text) }.to_str().unwrap_or("") };
                    log::warn!("mpv[{prefix}]: {}", text.trim_end());
                }
                MPV_EVENT_FILE_LOADED => {
                    shared.loaded.store(true, Ordering::Release);
                    log::info!("mpv: file loaded");
                }
                MPV_EVENT_PLAYBACK_RESTART => {
                    // Only clear when mpv is actually out of seeking/idle so slow CDN seeks
                    // aren't aborted and re-requested by resync.
                    let still_busy = handle.get_flag("seeking").unwrap_or(true)
                        || handle.get_flag("paused-for-cache").unwrap_or(false)
                        || (last_paused == Some(false) && handle.get_flag("core-idle").unwrap_or(true));
                    if !still_busy {
                        seek_in_flight = None;
                    }
                }
                MPV_EVENT_VIDEO_RECONFIG => {
                    if let (Some(w), Some(h)) = (get_i64(api, &handle, "video-params/w"), get_i64(api, &handle, "video-params/h"))
                        && w > 0
                        && h > 0
                    {
                        shared.width.store(w as u32, Ordering::Relaxed);
                        shared.height.store(h as u32, Ordering::Relaxed);
                        log::info!("mpv: video size {w}x{h}");
                    }
                }
                MPV_EVENT_PROPERTY_CHANGE if !ev.data.is_null() => {
                    let prop = unsafe { &*(ev.data as *const MpvEventProperty) };
                    match ev.reply_userdata {
                        OBS_WIDTH if prop.format == MPV_FORMAT_INT64 && !prop.data.is_null() => {
                            let w = unsafe { *(prop.data as *const i64) };
                            if w > 0 {
                                shared.width.store(w as u32, Ordering::Relaxed);
                            }
                        }
                        OBS_HEIGHT if prop.format == MPV_FORMAT_INT64 && !prop.data.is_null() => {
                            let h = unsafe { *(prop.data as *const i64) };
                            if h > 0 {
                                shared.height.store(h as u32, Ordering::Relaxed);
                            }
                        }
                        OBS_HWDEC if prop.format == MPV_FORMAT_STRING && !prop.data.is_null() => {
                            let s_ptr = unsafe { *(prop.data as *const *const c_char) };
                            if !s_ptr.is_null() && !logged_hwdec {
                                let hw = unsafe { CStr::from_ptr(s_ptr).to_string_lossy() };
                                if !hw.is_empty() && hw != "no" {
                                    log::info!("mpv: hardware decoding active ({hw})");
                                    logged_hwdec = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                MPV_EVENT_END_FILE if !ev.data.is_null() => {
                    let end = unsafe { &*(ev.data as *const MpvEventEndFile) };
                    if end.reason == MPV_END_FILE_REASON_ERROR {
                        log::warn!("mpv: playback error: {}", err_str(api, end.error));
                        shared.failed.store(true, Ordering::Relaxed);
                        return;
                    }
                }
                _ => {}
            }
        }

        if shared.stop.load(Ordering::Relaxed) || !shared.loaded.load(Ordering::Acquire) {
            continue;
        }

        let audio_playing = status.is_playing();
        let audio_pos = status.position_smooth().as_secs_f64();
        let audio_speed = (status.speed() as f64).clamp(0.25, 4.0);
        let paused = !audio_playing;
        let now = Instant::now();
        let wall_dt = now.duration_since(last_tick).as_secs_f64();
        last_tick = now;

        let expected_audio = last_audio_pos.map_or(audio_pos, |prev| if audio_playing { prev + wall_dt * audio_speed } else { prev });
        let user_jumped = last_audio_pos.is_some() && (audio_pos - expected_audio).abs() > 0.6;
        last_audio_pos = Some(audio_pos);

        if last_paused != Some(paused)
            && handle.set_flag("pause", paused) >= 0
        {
            last_paused = Some(paused);
        }

        if let Some(ps) = &proxy
            && last_proxy_log.elapsed() >= Duration::from_secs(1)
        {
            let mbps = ps.avg_speed_mbps();
            if mbps > 0.01 {
                log::debug!("mpv proxy: chunk throughput {mbps:.2} MB/s");
            }
            last_proxy_log = Instant::now();
        }

        // Only force-seek immediately when the user actually moved the audio timeline.
        if user_jumped {
            let target = format!("{audio_pos:.3}");
            log::info!("mpv seek (user): -> {audio_pos:.2}s");
            handle.command_async(0, &["seek", &target, "absolute+exact"]);
            last_seek = Instant::now();
            seek_in_flight = Some(last_seek);
            if last_speed != Some(audio_speed) && handle.set_double("speed", audio_speed) >= 0 {
                last_speed = Some(audio_speed);
            }
            continue;
        }

        // Wait cleanly for an in-flight seek (up to 6s) and never interrupt buffering.
        if let Some(started) = seek_in_flight {
            if started.elapsed() < Duration::from_secs(6) {
                continue;
            }
            seek_in_flight = None;
        }
        let is_buffering = handle.get_flag("paused-for-cache").unwrap_or(true)
            || handle.get_flag("seeking").unwrap_or(true)
            || (!paused && handle.get_flag("core-idle").unwrap_or(true));
        if is_buffering {
            continue;
        }

        let Some(mpv_pos) = handle.get_double("time-pos") else { continue };
        let drift = audio_pos - mpv_pos;

        if paused {
            let moved_target = last_paused_seek_target.is_none_or(|t| (t - audio_pos).abs() > 0.15);
            if moved_target && drift.abs() > 0.15 && last_seek.elapsed() >= Duration::from_millis(300) {
                let target = format!("{audio_pos:.3}");
                log::info!("mpv seek (paused): {mpv_pos:.2} -> {audio_pos:.2} (drift {drift:+.2}s)");
                handle.command_async(0, &["seek", &target, "absolute+exact"]);
                last_seek = Instant::now();
                last_paused_seek_target = Some(audio_pos);
                seek_in_flight = Some(last_seek);
            }
            continue;
        }
        last_paused_seek_target = None;

        if drift.abs() > 2.0 && last_seek.elapsed() >= Duration::from_secs(4) {
            let target = format!("{audio_pos:.3}");
            log::info!("mpv seek (resync): {mpv_pos:.2} -> {audio_pos:.2} (drift {drift:+.2}s)");
            handle.command_async(0, &["seek", &target, "absolute+exact"]);
            last_seek = Instant::now();
            seek_in_flight = Some(last_seek);
            if last_speed != Some(audio_speed) && handle.set_double("speed", audio_speed) >= 0 {
                last_speed = Some(audio_speed);
            }
        } else {
            // Imperceptible speed nudge keeps A/V tightly locked without dropping 60 Hz frames.
            let target_speed = if drift.abs() > 0.05 {
                (audio_speed * (1.0 + (drift * 0.25).clamp(-0.04, 0.04))).clamp(0.25, 4.0)
            } else {
                audio_speed
            };
            if last_speed.is_none_or(|s| (s - target_speed).abs() > 0.005)
                && handle.set_double("speed", target_speed) >= 0
            {
                last_speed = Some(target_speed);
            }
        }
    }
}

fn get_i64(api: &Api, handle: &Handle, key: &str) -> Option<i64> {
    let k = CString::new(key).ok()?;
    let mut v: i64 = 0;
    let r = unsafe { (api.get_property)(handle.ptr, k.as_ptr(), MPV_FORMAT_INT64, (&mut v as *mut i64).cast()) };
    (r >= 0).then_some(v)
}
