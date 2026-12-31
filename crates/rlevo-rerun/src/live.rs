//! Suite-scoped live gRPC streaming server (`rlevo-rerun/live`).
//!
//! When [`LiveConfig`] is attached to [`crate::RerunConfig`], [`crate::RerunSink`]
//! hosts one loopback-only Rerun gRPC server for the suite and fans every trial,
//! cross-seed band, summary, and live blueprint into it alongside the on-disk
//! `.rrd` / `.rbl` files.

use std::collections::HashMap;
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use rerun::external::re_log_msg::{BlueprintActivationCommand, LogMsg};
use rerun::grpc_server::GrpcServerSink;
use rerun::sink::{LogSink, SinkFlushError};
use rerun::{MemoryLimit, ServerOptions};

/// Loopback bind address for the live gRPC server. Never exposed on
/// non-loopback interfaces (`0.0.0.0`).
const BIND_IP: &str = "127.0.0.1";

/// Maximum duration [`SharedLiveSink::flush_blocking`] and [`LiveServer::flush`]
/// will wait for the live gRPC server queue so a live hiccup never hangs a
/// suite or masks an on-disk `FileSink` error.
pub(crate) const LIVE_FLUSH_TIMEOUT: Duration = Duration::from_secs(5);

/// Startup readiness barrier timeout after constructing [`GrpcServerSink`].
const STARTUP_BARRIER_TIMEOUT: Duration = Duration::from_secs(2);

/// Maximum ephemeral-port bind retries when `port == 0` hits a TOCTOU collision
/// between probing an OS-assigned port and [`GrpcServerSink::new`] re-binding it.
const EPHEMERAL_RETRIES: usize = 3;

/// Grace window for re-binding a loopback port that this process recently
/// stopped, accommodating [`GrpcServerSink::drop`]'s asynchronous server thread
/// exit without delaying failure on externally occupied ports.
const PORT_RELEASE_GRACE: Duration = Duration::from_millis(250);

/// Poll interval while waiting for a recently stopped port to release.
const PORT_RELEASE_POLL: Duration = Duration::from_millis(10);

/// Ports recently released by dropped [`LiveServer`] instances in this process.
static RECENTLY_STOPPED: LazyLock<Mutex<HashMap<u16, Instant>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

/// Configuration for [`crate::RerunSink`]'s live gRPC streaming server.
///
/// The server always binds strictly to loopback (`127.0.0.1`) so live training
/// streams are never exposed to the local network. On-disk `.rrd` and `.rbl`
/// files are always written alongside the live stream.
///
/// `#[non_exhaustive]`: construct via [`LiveConfig::new`] or [`Default::default`]
/// and adjust fields with [`LiveConfig::with_port`] and
/// [`LiveConfig::with_memory_limit_bytes`].
///
/// # Examples
///
/// ```no_run
/// use rlevo_rerun::{LiveConfig, RerunConfig, RerunSink};
///
/// let config = RerunConfig::new("runs", "ppo")
///     .with_live(LiveConfig::new().with_port(0));
/// let sink = RerunSink::new(config)?;
/// // After `on_suite_start`, read the bound loopback URI:
/// let _url = sink.live_url();
/// # Ok::<(), rlevo_rerun::RerunError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct LiveConfig {
    /// Loopback TCP port (`127.0.0.1:<port>`) the live gRPC server listens on.
    ///
    /// Defaults to [`Self::DEFAULT_PORT`] (`9876`). Set to `0` to ask the OS
    /// for an ephemeral loopback port; read the bound URI back via
    /// [`crate::RerunSink::live_url`].
    pub port: u16,
    /// In-memory history budget in bytes for late-connecting viewers.
    ///
    /// Defaults to [`Self::DEFAULT_MEMORY_LIMIT_BYTES`] (`256 MiB`). When the
    /// server's buffered temporal chunks exceed this budget, the oldest
    /// temporal chunks are evicted FIFO while static data, store headers, and
    /// blueprints are retained. Set to `0` to disable history buffering
    /// (`MemoryLimit::ZERO`).
    pub memory_limit_bytes: u64,
}

impl LiveConfig {
    /// Default Rerun gRPC port (`9876`).
    pub const DEFAULT_PORT: u16 = 9876;

    /// Default in-memory history budget (`256 MiB`).
    pub const DEFAULT_MEMORY_LIMIT_BYTES: u64 = 256 * 1024 * 1024;

    /// Creates a live-streaming configuration with default loopback port
    /// ([`Self::DEFAULT_PORT`]) and memory limit
    /// ([`Self::DEFAULT_MEMORY_LIMIT_BYTES`]).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            port: Self::DEFAULT_PORT,
            memory_limit_bytes: Self::DEFAULT_MEMORY_LIMIT_BYTES,
        }
    }

    /// Sets the loopback TCP port (`0` requests an OS-assigned ephemeral port).
    #[must_use]
    pub const fn with_port(mut self, port: u16) -> Self {
        self.port = port;
        self
    }

    /// Sets the server's in-memory history budget in bytes (`0` disables
    /// history buffering).
    #[must_use]
    pub const fn with_memory_limit_bytes(mut self, memory_limit_bytes: u64) -> Self {
        self.memory_limit_bytes = memory_limit_bytes;
        self
    }
}

impl Default for LiveConfig {
    fn default() -> Self {
        Self::new()
    }
}

/// Builds Rerun's [`ServerOptions`] from [`LiveConfig`].
pub(crate) fn server_options(config: LiveConfig) -> ServerOptions {
    ServerOptions {
        memory_limit: MemoryLimit::from_bytes(config.memory_limit_bytes),
        ..Default::default()
    }
}

/// Synchronously probes binding `(BIND_IP, port)` and returns the actual bound
/// port, waiting briefly only if `port` was recently released by a dropped
/// [`LiveServer`] in this process.
fn probe_bind(port: u16) -> Result<u16, std::io::Error> {
    let grace_deadline = if port != 0 {
        let mut map = RECENTLY_STOPPED.lock();
        let now = Instant::now();
        map.retain(|_, &mut dropped_at| {
            now.saturating_duration_since(dropped_at) < PORT_RELEASE_GRACE
        });
        map.get(&port)
            .map(|&dropped_at| dropped_at + PORT_RELEASE_GRACE)
    } else {
        None
    };

    loop {
        match TcpListener::bind((BIND_IP, port)) {
            Ok(listener) => {
                let bound = listener.local_addr()?.port();
                drop(listener);
                if port != 0 {
                    RECENTLY_STOPPED.lock().remove(&port);
                }
                return Ok(bound);
            }
            Err(err)
                if err.kind() == std::io::ErrorKind::AddrInUse
                    && grace_deadline.is_some_and(|deadline| Instant::now() < deadline) =>
            {
                std::thread::sleep(PORT_RELEASE_POLL);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Suite-scoped live gRPC server owned by `Run` in [`crate::RerunSink`].
pub(crate) struct LiveServer {
    sink: Option<Box<dyn LogSink>>,
    url: String,
    port: u16,
    bound_socket: bool,
    warned_error: AtomicBool,
}

impl std::fmt::Debug for LiveServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiveServer")
            .field("url", &self.url)
            .field("port", &self.port)
            .field("bound_socket", &self.bound_socket)
            .finish_non_exhaustive()
    }
}

impl LiveServer {
    /// Starts a loopback-only Rerun gRPC server for `config`.
    ///
    /// Probes the socket synchronously first so bind conflicts surface
    /// immediately, then verifies startup readiness with a bounded
    /// `flush_blocking` barrier on [`GrpcServerSink`] (retrying up to three
    /// times when `config.port == 0` hits an ephemeral-port TOCTOU collision).
    pub(crate) fn start(config: LiveConfig) -> Result<Self, String> {
        let max_attempts = if config.port == 0 {
            EPHEMERAL_RETRIES
        } else {
            1
        };
        let mut last_error = String::new();

        for attempt in 0..max_attempts {
            let bound_port = match probe_bind(config.port) {
                Ok(port) => port,
                Err(error) => {
                    return Err(format!("could not bind {BIND_IP}:{}: {error}", config.port));
                }
            };

            let grpc_sink = match GrpcServerSink::new(BIND_IP, bound_port, server_options(config)) {
                Ok(sink) => sink,
                Err(error) => {
                    return Err(format!(
                        "invalid bind address {BIND_IP}:{bound_port}: {error}"
                    ));
                }
            };

            match grpc_sink.flush_blocking(STARTUP_BARRIER_TIMEOUT) {
                Ok(()) => {
                    // Format directly from raw `origin.{scheme, host, port}`
                    // rather than `ProxyUri::to_string()` or `Origin::as_url()`,
                    // because `re_uri`'s `Display` rewrites `0.0.0.0` to
                    // `127.0.0.1` and would mask a non-loopback bind bug.
                    let uri = grpc_sink.uri();
                    let origin = &uri.origin;
                    let url = format!("{}://{}:{}/proxy", origin.scheme, origin.host, origin.port);
                    return Ok(Self {
                        sink: Some(Box::new(grpc_sink)),
                        url,
                        port: origin.port,
                        bound_socket: true,
                        warned_error: AtomicBool::new(false),
                    });
                }
                Err(SinkFlushError::Failed { message }) => {
                    last_error =
                        format!("gRPC server failed to start on {BIND_IP}:{bound_port}: {message}");
                    if config.port == 0 && attempt + 1 < max_attempts {
                        continue;
                    }
                    return Err(last_error);
                }
                Err(SinkFlushError::Timeout) => {
                    return Err(format!(
                        "timed out waiting for gRPC server startup on {BIND_IP}:{bound_port}"
                    ));
                }
            }
        }

        Err(last_error)
    }

    /// Wraps an arbitrary [`LogSink`] for deterministic in-process tests
    /// without binding a real socket.
    #[cfg(test)]
    pub(crate) fn from_test_sink(port: u16, sink: Box<dyn LogSink>) -> Self {
        Self {
            sink: Some(sink),
            url: format!("rerun+http://{BIND_IP}:{port}/proxy"),
            port,
            bound_socket: false,
            warned_error: AtomicBool::new(false),
        }
    }

    /// The proxy URI a Rerun viewer connects to (`rerun+http://127.0.0.1:<port>/proxy`).
    pub(crate) fn url(&self) -> &str {
        &self.url
    }

    /// Shell command that opens the Rerun viewer connected to this live server.
    pub(crate) fn connect_command(&self) -> String {
        format!("rerun {}", self.url)
    }

    /// Returns a cloneable [`LogSink`] handle that fans messages into this
    /// server without taking ownership of server shutdown.
    pub(crate) fn shared_sink(self: &Arc<Self>) -> SharedLiveSink {
        SharedLiveSink(Arc::clone(self))
    }

    /// Sends a blueprint store and its activation command to the live server.
    pub(crate) fn send_blueprint(
        &self,
        messages: Vec<LogMsg>,
        activation: BlueprintActivationCommand,
    ) {
        if let Some(sink) = &self.sink {
            sink.send_blueprint(messages, activation);
        }
    }

    /// Flushes queued live messages with [`LIVE_FLUSH_TIMEOUT`], warning at
    /// most once on failure.
    pub(crate) fn flush(&self) {
        self.flush_with_timeout(LIVE_FLUSH_TIMEOUT);
    }

    /// Flushes queued live messages up to `timeout.min(LIVE_FLUSH_TIMEOUT)`,
    /// logging a single warning on failure.
    pub(crate) fn flush_with_timeout(&self, timeout: Duration) {
        let Some(sink) = &self.sink else {
            return;
        };
        let bounded = timeout.min(LIVE_FLUSH_TIMEOUT);
        if let Err(error) = sink.flush_blocking(bounded)
            && !self.warned_error.swap(true, Ordering::Relaxed)
        {
            tracing::warn!(
                target: "rlevo_rerun",
                url = %self.url,
                %error,
                "live rerun server flush did not complete cleanly; on-disk recordings are unaffected"
            );
        }
    }
}

impl Drop for LiveServer {
    fn drop(&mut self) {
        // Drop the underlying `GrpcServerSink` FIRST so its blocking flush
        // finishes and `server_shutdown_signal.stop()` is signalled before
        // recording the release timestamp.
        drop(self.sink.take());
        if self.bound_socket {
            let mut map = RECENTLY_STOPPED.lock();
            let now = Instant::now();
            map.retain(|_, &mut dropped_at| {
                now.saturating_duration_since(dropped_at) < PORT_RELEASE_GRACE
            });
            map.insert(self.port, now);
        }
    }
}

/// Cloneable [`LogSink`] adapter that fans messages from a trial, band, or
/// summary [`rerun::RecordingStream`] into the suite's single [`LiveServer`].
///
/// Dropping a `SharedLiveSink` never tears down the server, and
/// [`LogSink::request_shutdown`] is an intentional no-op so ending one trial
/// stream does not disrupt sibling trials or end-of-suite bands and summaries.
#[derive(Clone, Debug)]
pub(crate) struct SharedLiveSink(Arc<LiveServer>);

impl LogSink for SharedLiveSink {
    fn send(&self, msg: LogMsg) {
        if let Some(sink) = &self.0.sink {
            sink.send(msg);
        }
    }

    fn send_all(&self, messages: Vec<LogMsg>) {
        if let Some(sink) = &self.0.sink {
            sink.send_all(messages);
        }
    }

    fn flush_blocking(&self, timeout: Duration) -> Result<(), SinkFlushError> {
        self.0.flush_with_timeout(timeout.min(LIVE_FLUSH_TIMEOUT));
        // Never return `Err` to `MultiSink::flush_blocking` so a live hiccup
        // cannot mask an on-disk `FileSink` error or fail trial flushing.
        Ok(())
    }

    fn defers_finalization_to_shutdown(&self) -> bool {
        false
    }

    fn request_shutdown(&self) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn live_config_defaults_and_const_builders() {
        let default = LiveConfig::default();
        assert_eq!(default, LiveConfig::new());
        assert_eq!(default.port, 9876);
        assert_eq!(default.memory_limit_bytes, 256 * 1024 * 1024);

        let custom = LiveConfig::new()
            .with_port(0)
            .with_memory_limit_bytes(64 * 1024 * 1024);
        assert_eq!(custom.port, 0);
        assert_eq!(custom.memory_limit_bytes, 64 * 1024 * 1024);
    }

    #[test]
    fn server_options_maps_memory_limit_including_zero() {
        let default_opts = server_options(LiveConfig::default());
        assert_eq!(
            default_opts.memory_limit,
            MemoryLimit::from_bytes(LiveConfig::DEFAULT_MEMORY_LIMIT_BYTES)
        );

        let custom_opts = server_options(LiveConfig::new().with_memory_limit_bytes(12_345));
        assert_eq!(custom_opts.memory_limit, MemoryLimit::from_bytes(12_345));

        let zero_opts = server_options(LiveConfig::new().with_memory_limit_bytes(0));
        assert_eq!(zero_opts.memory_limit, MemoryLimit::ZERO);
    }

    #[test]
    fn live_server_binds_loopback_with_unrewritten_host() {
        let server = LiveServer::start(LiveConfig::new().with_port(0)).expect("live server");
        let url = server.url();
        assert!(
            url.starts_with("rerun+http://127.0.0.1:"),
            "live server must bind loopback 127.0.0.1, got: {url}"
        );
        assert!(url.ends_with("/proxy"), "expected /proxy URI, got: {url}");
        assert_eq!(server.connect_command(), format!("rerun {url}"));
        assert_ne!(server.port, 0);
    }

    #[test]
    fn live_server_returns_err_immediately_when_port_is_occupied() {
        let blocker = TcpListener::bind(("127.0.0.1", 0)).expect("bind blocker");
        let occupied_port = blocker.local_addr().expect("local addr").port();

        let started = Instant::now();
        let err = LiveServer::start(LiveConfig::new().with_port(occupied_port))
            .expect_err("occupied port must fail");
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "externally occupied port must fail immediately without waiting"
        );
        assert!(
            err.contains(&occupied_port.to_string()),
            "error should name the port: {err}"
        );
        drop(blocker);
    }

    #[test]
    fn live_server_allows_consecutive_fixed_port_restart() {
        let probe = TcpListener::bind(("127.0.0.1", 0)).expect("reserve free port");
        let port = probe.local_addr().expect("local addr").port();
        drop(probe);

        let first = LiveServer::start(LiveConfig::new().with_port(port)).expect("first bind");
        assert_eq!(first.url(), format!("rerun+http://127.0.0.1:{port}/proxy"));
        drop(first);

        let second = LiveServer::start(LiveConfig::new().with_port(port))
            .expect("second bind on same fixed port after drop must succeed");
        assert_eq!(second.url(), format!("rerun+http://127.0.0.1:{port}/proxy"));
        drop(second);
    }

    struct RecordingMockSink {
        sent: Arc<AtomicUsize>,
        shutdown_calls: Arc<AtomicUsize>,
        flush_timeouts: Arc<Mutex<Vec<Duration>>>,
        fail_flush: bool,
    }

    impl LogSink for RecordingMockSink {
        fn send(&self, _msg: LogMsg) {
            self.sent.fetch_add(1, Ordering::Relaxed);
        }

        fn flush_blocking(&self, timeout: Duration) -> Result<(), SinkFlushError> {
            self.flush_timeouts.lock().push(timeout);
            if self.fail_flush {
                Err(SinkFlushError::Timeout)
            } else {
                Ok(())
            }
        }

        fn defers_finalization_to_shutdown(&self) -> bool {
            true
        }

        fn request_shutdown(&self) {
            self.shutdown_calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn shared_live_sink_never_forwards_shutdown_and_clamps_flush_timeout() {
        let sent = Arc::new(AtomicUsize::new(0));
        let shutdown_calls = Arc::new(AtomicUsize::new(0));
        let flush_timeouts = Arc::new(Mutex::new(Vec::new()));

        let mock = RecordingMockSink {
            sent: Arc::clone(&sent),
            shutdown_calls: Arc::clone(&shutdown_calls),
            flush_timeouts: Arc::clone(&flush_timeouts),
            fail_flush: true,
        };
        let server = Arc::new(LiveServer::from_test_sink(9876, Box::new(mock)));
        let shared = server.shared_sink();

        assert!(
            !shared.defers_finalization_to_shutdown(),
            "SharedLiveSink must never report deferred finalization"
        );

        // `request_shutdown` must be an intentional no-op.
        shared.request_shutdown();
        assert_eq!(shutdown_calls.load(Ordering::Relaxed), 0);

        // `Duration::MAX` from `RecordingStream::flush_blocking()` must clamp
        // to `LIVE_FLUSH_TIMEOUT` and still return `Ok(())` on live flush error.
        shared
            .flush_blocking(Duration::MAX)
            .expect("live flush error must not propagate through SharedLiveSink");
        shared
            .flush_blocking(Duration::from_millis(50))
            .expect("smaller timeout preserved");
        assert_eq!(
            *flush_timeouts.lock(),
            vec![LIVE_FLUSH_TIMEOUT, Duration::from_millis(50)]
        );
        assert!(
            server.warned_error.load(Ordering::Relaxed),
            "failed flush sets warn-once latch"
        );

        // Dropping `shared` leaves `server` alive (`Arc` refcount > 0).
        drop(shared);
        assert_eq!(shutdown_calls.load(Ordering::Relaxed), 0);
        assert_eq!(Arc::strong_count(&server), 1);
    }
}
