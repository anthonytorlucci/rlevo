//! End-to-end integration tests for `rlevo-rerun/live` (loopback gRPC server,
//! wire-level `re_relay_client::read::stream` read-back, on-disk `.rrd`/`.rbl`
//! verification, bind-error fallback, 200 ms flush cadence + env override,
//! memory-limit eviction, generation runs, `RERUN=off`, and fixed-port reuse).

mod common;

use std::collections::BTreeMap;
use std::net::TcpListener;
use std::process::Command;
use std::sync::Once;
use std::time::{Duration, Instant};

use rerun::external::re_relay_client::read::stream as read_relay_stream;
use rerun::external::re_uri::{RedapUri, RelayUri};
use rlevo_core::environment::EpisodeStatus;
use rlevo_core::render::{Image, Point2, Scene};
use rlevo_harness::metrics::Metric;
use rlevo_harness::sink::{Boundary, Frame, RunSink};
use rlevo_harness::suite::{SuiteInfo, TrialInfo, TrialKey};
use rlevo_harness::summary::{EpisodeSummary, Phase, SuiteSummary, TrialSummary};
use rlevo_rerun::{LiveConfig, RerunConfig, RerunSink, UpdateLayer};
use tracing_subscriber::layer::SubscriberExt as _;
use tracing_subscriber::util::SubscriberInitExt as _;

static INIT_UPDATE_LAYER: Once = Once::new();

fn ensure_update_layer() {
    INIT_UPDATE_LAYER.call_once(|| {
        let _ = tracing_subscriber::registry()
            .with(UpdateLayer::new())
            .try_init();
    });
}

fn parse_relay_uri(url: &str) -> RelayUri {
    match url.parse::<RedapUri>().expect("valid rerun URI") {
        RedapUri::Relay(relay) => relay,
        other => panic!("expected RelayUri, got {other:?}"),
    }
}

/// Drains available messages from `rx` until quiet for `idle_wait` (capped at
/// `max_wait`), returning `(debug_strings, is_connected_after_drain)`.
fn drain_grpc_messages(
    rt: &tokio::runtime::Runtime,
    url: &str,
    idle_wait: Duration,
    max_wait: Duration,
) -> (Vec<String>, bool) {
    let handle = re_async::AsyncRuntimeHandle::new_native(rt.handle().clone());
    let rx = read_relay_stream(&handle, parse_relay_uri(url));
    let deadline = Instant::now() + max_wait;
    let mut messages = Vec::new();
    let mut got_any = false;

    while Instant::now() < deadline {
        let wait = if got_any {
            idle_wait.min(deadline.saturating_duration_since(Instant::now()))
        } else {
            Duration::from_millis(500).min(deadline.saturating_duration_since(Instant::now()))
        };
        match rx.recv_timeout(wait) {
            Ok(smart) => {
                if let Some(data) = smart.into_data() {
                    assert_eq!(
                        data.variant_name(),
                        "LogMsg",
                        "expected LogMsg wire payload, got {}",
                        data.variant_name()
                    );
                    messages.push(format!("{data:?}"));
                    got_any = true;
                }
            }
            Err(_) if got_any => break,
            Err(_) => {}
        }
    }

    let connected = rx.is_connected();
    drop(rx);
    (messages, connected)
}

fn assert_all_wire_blueprints_default_not_active(messages: &[String]) {
    let cmds: Vec<&String> = messages
        .iter()
        .filter(|m| m.contains("BlueprintActivationCommand"))
        .collect();
    assert!(
        !cmds.is_empty(),
        "expected at least one BlueprintActivationCommand over gRPC"
    );
    assert!(
        cmds.iter()
            .all(|m| m.contains("make_active: false") && m.contains("make_default: true")),
        "every BlueprintActivationCommand over gRPC must carry make_active=false, make_default=true: {cmds:#?}"
    );
}

fn run_two_trial_episodic_suite(
    sink: &mut RerunSink,
    run_id: &str,
    env_id: &str,
    emit_updates: bool,
) {
    let suite = SuiteInfo::new(
        "episodic-live".to_string(),
        vec![env_id.to_string()],
        2,
        None,
        run_id.to_string(),
    );
    sink.on_suite_start(&suite);

    let mut trial_reports = Vec::new();
    for trial_idx in 0_u32..2 {
        let idx = usize::try_from(trial_idx).expect("fits usize");
        let info = TrialInfo::new(
            TrialKey {
                env_idx: 0,
                trial_idx: idx,
            },
            env_id.to_string(),
            100 + u64::from(trial_idx),
        );
        sink.on_trial_start(&info);

        let span = emit_updates.then(|| {
            tracing::info_span!(
                target: "rlevo_harness",
                "trial",
                run = run_id,
                env_idx = 0_u64,
                trial = u64::from(trial_idx)
            )
        });
        let entered = span.as_ref().map(tracing::Span::enter);

        if trial_idx == 0 {
            let components = BTreeMap::new();
            let scene = Scene::new().with_points("actor", [Point2::new(0.5, 0.25)]);
            let frame = Frame::new(
                Phase::Evaluation,
                0,
                0,
                0,
                Some(1.0),
                &components,
                Some(&scene),
            );
            sink.on_frame(&info, &frame);
        }

        if emit_updates {
            tracing::info!(
                target: rlevo_core::fitness::UPDATE_TARGET,
                step = 4_u64,
                "rl/policy_loss" = 0.5_f64
            );
        }

        let ep = EpisodeSummary::new(
            Phase::Evaluation,
            0,
            10.0 + f64::from(trial_idx) * 4.0,
            8,
            EpisodeStatus::Terminated,
        );
        sink.on_episode(&info, &ep);
        sink.on_metrics(
            &info,
            Boundary::EvaluationEpisode { index: 0, step: 8 },
            &[Metric::Scalar {
                name: "rl/loss".to_string(),
                value: 0.25 + f64::from(trial_idx) * 0.1,
            }],
        );
        drop(entered);

        let mut report = TrialSummary::new(info.key, env_id.to_string(), info.trial_seed);
        report.episodes.push(ep);
        sink.on_trial_end(&info, &report);
        trial_reports.push(report);
    }

    let mut suite_report = SuiteSummary::new("episodic-live".to_string(), 7);
    suite_report.trials = trial_reports;
    sink.on_suite_end(&suite_report);
}

fn new_test_runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("tokio runtime")
}

#[test]
fn multi_trial_live_grpc_wire_and_on_disk_readback() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let run_id = "0000000000001001";
    let label = "live";
    let env_id = "env";

    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), label).with_live(LiveConfig::new().with_port(0)),
    )
    .expect("sink");

    ensure_update_layer();
    run_two_trial_episodic_suite(&mut sink, run_id, env_id, true);

    let url = sink
        .live_url()
        .expect("live_url must be Some when live server binds");
    assert!(
        url.starts_with("rerun+http://127.0.0.1:") && url.ends_with("/relay"),
        "live_url must be loopback 127.0.0.1 relay URI, got: {url}"
    );

    let rt = new_test_runtime();
    let (wire, connected) = drain_grpc_messages(
        &rt,
        &url,
        Duration::from_millis(250),
        Duration::from_secs(5),
    );
    assert!(
        connected,
        "gRPC client must remain connected after draining while sink is alive"
    );
    assert_all_wire_blueprints_default_not_active(&wire);

    let recording_msgs: Vec<&String> = wire
        .iter()
        .filter(|m| m.contains("StoreId(Recording,"))
        .collect();
    assert!(
        !recording_msgs.is_empty(),
        "expected Recording StoreId messages over gRPC"
    );
    for needle in [
        "rlevo-episodic:env",
        run_id,
        "entity_path: /metrics/episode_return/eval/env/live/0",
        "entity_path: /metrics/episode_return/eval/env/live/1",
        "entity_path: /metrics/episode_return/eval/env/live/band/mean",
        "entity_path: /metrics/rl/policy_loss/env/live/0",
        "entity_path: /env/env/live/0/actor",
        "entity_path: /summary/live",
    ] {
        assert!(
            recording_msgs.iter().any(|m| m.contains(needle)),
            "missing wire marker `{needle}` in {} Recording messages",
            recording_msgs.len()
        );
    }

    let run_dir = dir.path().join(run_id);
    for trial_idx in 0..2 {
        let trial_path = common::trial_file(dir.path(), run_id, label, 0, env_id, trial_idx);
        let rec = common::read(&trial_path);
        assert_eq!(rec.application_id, "rlevo-episodic:env");
        assert_eq!(rec.recording_id, run_id);
    }
    assert!(
        run_dir
            .join(format!("{label}.0-{env_id}.band.rrd"))
            .is_file()
    );
    assert!(run_dir.join(format!("{label}.summary.rrd")).is_file());

    let bp = common::read_blueprint(&common::blueprint_file(dir.path(), run_id, label));
    assert!(bp.make_default && !bp.make_active);
    common::assert_views_match_data(&bp, &run_dir);
    assert!(
        bp.views
            .iter()
            .any(|v| v.class == "TextDocument" && v.origin == "/summary/live"),
        "on-disk blueprint must contain Summary view"
    );
    drop(sink);
}

#[test]
fn bind_error_falls_back_to_file_only() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let blocker = TcpListener::bind(("127.0.0.1", 0)).expect("bind blocker");
    let occupied_port = blocker.local_addr().expect("local addr").port();

    let dir = tempfile::tempdir().expect("temp dir");
    let run_id = "0000000000001002";
    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), "fallback")
            .with_live(LiveConfig::new().with_port(occupied_port)),
    )
    .expect("sink");
    run_two_trial_episodic_suite(&mut sink, run_id, "env", false);

    assert!(
        sink.live_url().is_none(),
        "occupied port must fall back to file-only mode with live_url() == None"
    );
    let run_dir = dir.path().join(run_id);
    let bp = common::read_blueprint(&common::blueprint_file(dir.path(), run_id, "fallback"));
    assert!(bp.make_default && !bp.make_active);
    common::assert_views_match_data(&bp, &run_dir);
    drop(blocker);
}

/// Child entry point for testing live 200 ms flush cadence vs
/// `RERUN_FLUSH_TICK_SECS=10` override without mutating process env in-place.
#[test]
fn live_flush_cadence_child_runner() {
    let Ok(mode) = std::env::var("RLEVO_LIVE_FLUSH_CHILD") else {
        return;
    };
    let dir = tempfile::tempdir().expect("temp dir");
    let run_id = "0000000000001003";
    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), "cadence").with_live(LiveConfig::new().with_port(0)),
    )
    .expect("sink");
    let suite = SuiteInfo::new(
        "cadence".to_string(),
        vec!["env".to_string()],
        1,
        None,
        run_id.to_string(),
    );
    sink.on_suite_start(&suite);
    let info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        "env".to_string(),
        1,
    );
    sink.on_trial_start(&info);

    for step in 0_u32..3 {
        sink.on_metrics(
            &info,
            Boundary::TrainingEpisode {
                index: usize::try_from(step).expect("fits usize"),
                step: u64::from(step),
            },
            &[Metric::Scalar {
                name: "rl/loss".to_string(),
                value: f64::from(step),
            }],
        );
        if step < 2 {
            std::thread::sleep(Duration::from_millis(380));
        }
    }
    let report = TrialSummary::new(info.key, "env".to_string(), 1);
    sink.on_trial_end(&info, &report);
    let mut suite_report = SuiteSummary::new("cadence".to_string(), 1);
    suite_report.trials = vec![report];
    sink.on_suite_end(&suite_report);

    let trial_path = common::trial_file(dir.path(), run_id, "cadence", 0, "env", 0);
    let rec = common::read_as_written(&trial_path);
    let entity = common::path("/metrics/rl/loss/env/cadence/0");
    let chunks = rec.chunks(&entity);
    match mode.as_str() {
        "default_200ms" => assert_eq!(
            chunks, 3,
            "default 200 ms live flush cadence must emit 3 chunks for 3 rows spaced 380 ms apart"
        ),
        "override_10s" => assert_eq!(
            chunks, 1,
            "RERUN_FLUSH_TICK_SECS=10 must override live 200 ms cadence and batch into 1 chunk"
        ),
        other => panic!("unexpected mode: {other}"),
    }
}

#[test]
fn live_flush_cadence_200ms_and_env_override() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let exe = std::env::current_exe().expect("current test binary");

    // Case 1: default 200 ms live cadence (`RERUN_FLUSH_TICK_SECS` unset).
    let status_default = Command::new(&exe)
        .args(["--exact", "live_flush_cadence_child_runner", "--nocapture"])
        .env_remove("RERUN_FLUSH_TICK_SECS")
        .env("RLEVO_LIVE_FLUSH_CHILD", "default_200ms")
        .status()
        .expect("spawn default cadence child");
    assert!(
        status_default.success(),
        "default 200 ms live flush cadence child failed"
    );

    // Case 2: `RERUN_FLUSH_TICK_SECS=10` overrides live cadence.
    let status_override = Command::new(&exe)
        .args(["--exact", "live_flush_cadence_child_runner", "--nocapture"])
        .env("RERUN_FLUSH_TICK_SECS", "10")
        .env("RLEVO_LIVE_FLUSH_CHILD", "override_10s")
        .status()
        .expect("spawn override cadence child");
    assert!(
        status_override.success(),
        "RERUN_FLUSH_TICK_SECS=10 override child failed"
    );
}

fn log_heavy_rgb_suite(
    sink: &mut RerunSink,
    run_id: &str,
    env_id: &str,
    total_frames: u32,
) -> Duration {
    let suite = SuiteInfo::new(
        "evict-suite".to_string(),
        vec![env_id.to_string()],
        1,
        None,
        run_id.to_string(),
    );
    sink.on_suite_start(&suite);
    let info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        env_id.to_string(),
        42,
    );
    sink.on_trial_start(&info);

    let (width, height) = (1024_u32, 700_u32);
    let components = BTreeMap::new();
    let mut max_frame_latency = Duration::ZERO;
    for i in 0..total_frames {
        // Fill with incompressible deterministic pseudo-random bytes so LZ4
        // wire compression does not shrink each ~2.15 MiB RGB frame below the
        // 3 MiB live memory budget.
        let mut state =
            0x9e37_79b9_7f4a_7c15_u64 ^ (u64::from(i) + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let len = (width as usize) * (height as usize) * 3;
        let mut pixels = vec![0_u8; len];
        for chunk in pixels.chunks_mut(8) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let bytes = state.to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
        let image = Image::rgb24(width, height, pixels).expect("valid rgb24 image");
        let scene = Scene::new().with_image("rgb", image);
        let frame = Frame::new(
            Phase::Evaluation,
            0,
            usize::try_from(i).expect("small"),
            u64::from(i),
            Some(1.0),
            &components,
            Some(&scene),
        );
        let started = Instant::now();
        sink.on_frame(&info, &frame);
        max_frame_latency = max_frame_latency.max(started.elapsed());
    }

    let ep = EpisodeSummary::new(
        Phase::Evaluation,
        0,
        f64::from(total_frames),
        usize::try_from(total_frames).expect("small"),
        EpisodeStatus::Terminated,
    );
    sink.on_episode(&info, &ep);
    sink.on_metrics(
        &info,
        Boundary::EvaluationEpisode {
            index: 0,
            step: u64::from(total_frames),
        },
        &[],
    );
    let mut trial_report = TrialSummary::new(info.key, env_id.to_string(), 42);
    trial_report.episodes.push(ep);
    sink.on_trial_end(&info, &trial_report);

    let mut suite_report = SuiteSummary::new("evict-suite".to_string(), 42);
    suite_report.trials = vec![trial_report];
    sink.on_suite_end(&suite_report);
    max_frame_latency
}

#[test]
fn non_blocking_without_viewer_and_memory_limit_eviction() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let run_id = "0000000000001004";
    let label = "evict";
    let env_id = "cam";
    let total_frames = 8_u32;

    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), label).with_live(
            LiveConfig::new()
                .with_port(0)
                .with_memory_limit_bytes(5 * 1024 * 1024),
        ),
    )
    .expect("sink");

    let max_frame_latency = log_heavy_rgb_suite(&mut sink, run_id, env_id, total_frames);
    assert!(
        max_frame_latency < Duration::from_secs(2),
        "live logging without a viewer must stay non-blocking, max frame latency: {max_frame_latency:?}"
    );
    let url = sink.live_url().expect("live url");

    let frame_entity = format!("/env/{env_id}/{label}/0/rgb");
    let trial_path = common::trial_file(dir.path(), run_id, label, 0, env_id, 0);
    let disk_rec = common::read_as_written(&trial_path);
    let disk_frame_chunks = disk_rec.chunks(&common::path(&frame_entity));
    let disk_frame_rows = common::row_times(&disk_rec, &common::path(&frame_entity), "frame");
    assert_eq!(
        disk_frame_rows.len(),
        usize::try_from(total_frames).expect("small"),
        "on-disk .rrd must retain all logged frames"
    );
    assert!(
        disk_frame_chunks >= 4,
        "expected >= 4 temporal frame chunks on disk, got {disk_frame_chunks}"
    );

    let rt = new_test_runtime();
    let (wire, connected) = drain_grpc_messages(
        &rt,
        &url,
        Duration::from_millis(250),
        Duration::from_secs(5),
    );
    assert!(
        connected,
        "late gRPC client must stay connected after draining"
    );
    assert_all_wire_blueprints_default_not_active(&wire);
    assert!(
        wire.iter()
            .any(|m| m.contains("SetStoreInfo") && m.contains(run_id)),
        "persistent SetStoreInfo must survive eviction"
    );
    assert!(
        wire.iter().any(|m| {
            m.contains("StoreId(Recording,")
                && m.contains(&format!("entity_path: /summary/{label}"))
        }),
        "static Markdown summary must survive temporal eviction"
    );

    let frame_marker = format!("entity_path: {frame_entity}");
    let live_frame_chunks = wire
        .iter()
        .filter(|m| m.contains("StoreId(Recording,") && m.contains(&frame_marker))
        .count();
    assert!(
        (1..disk_frame_chunks).contains(&live_frame_chunks),
        "expected FIFO eviction to retain 1..{disk_frame_chunks} live frame chunks, got {live_frame_chunks}"
    );
    drop(sink);
}

/// Child entry point for `RERUN=off` live verification.
#[test]
fn live_rerun_off_child_runner() {
    if std::env::var("RLEVO_LIVE_RERUN_OFF_CHILD").is_err() {
        return;
    }
    let dir = tempfile::tempdir().expect("temp dir");
    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), "off").with_live(LiveConfig::new().with_port(0)),
    )
    .expect("sink");
    run_two_trial_episodic_suite(&mut sink, "0000000000001005", "env", false);
    assert!(
        sink.live_url().is_none(),
        "RERUN=off must not start a live server"
    );
    assert!(
        sink.files().is_empty(),
        "RERUN=off must not report written files"
    );
    assert!(
        !dir.path().join("0000000000001005").exists(),
        "RERUN=off must not create the run directory"
    );
}

fn run_single_gen_suite(
    sink: &mut RerunSink,
    suite_name: &str,
    run_id: &str,
    env_id: &str,
    metrics: &[(&str, f64)],
) {
    let suite = SuiteInfo::new(
        suite_name.to_string(),
        vec![env_id.to_string()],
        1,
        None,
        run_id.to_string(),
    );
    sink.on_suite_start(&suite);
    let info = TrialInfo::new(
        TrialKey {
            env_idx: 0,
            trial_idx: 0,
        },
        env_id.to_string(),
        1,
    );
    sink.on_trial_start(&info);
    let payload: Vec<Metric> = metrics
        .iter()
        .map(|&(name, value)| Metric::Scalar {
            name: name.to_string(),
            value,
        })
        .collect();
    sink.on_metrics(&info, Boundary::Generation { generation: 1 }, &payload);

    let mut trial_report = TrialSummary::new(info.key, env_id.to_string(), 1);
    for &(name, value) in metrics {
        trial_report.scalars.insert(name.to_string(), value);
    }
    sink.on_trial_end(&info, &trial_report);
    let mut suite_report = SuiteSummary::new(suite_name.to_string(), 1);
    suite_report.trials = vec![trial_report];
    sink.on_suite_end(&suite_report);
}

#[test]
fn generation_ea_coea_rerun_off_and_fixed_port_reuse() {
    if !rerun::decide_logging_enabled(true) {
        return;
    }
    let rt = new_test_runtime();

    let probe = TcpListener::bind(("127.0.0.1", 0)).expect("reserve port");
    let fixed_port = probe.local_addr().expect("local addr").port();
    drop(probe);
    let expected_url = format!("rerun+http://127.0.0.1:{fixed_port}/relay");

    let dir = tempfile::tempdir().expect("temp dir");
    let mut sink = RerunSink::new(
        RerunConfig::new(dir.path(), "gen").with_live(LiveConfig::new().with_port(fixed_port)),
    )
    .expect("sink");

    let ea_run_id = "0000000000001006";
    run_single_gen_suite(
        &mut sink,
        "ea-live",
        ea_run_id,
        "sphere",
        &[
            ("ea/best_fitness", -1.0),
            ("ea/fitness/whisker_lo", -5.0),
            ("ea/fitness/q25", -3.0),
            ("ea/fitness/median", -2.0),
            ("ea/fitness/q75", -1.5),
            ("ea/fitness/whisker_hi", -1.0),
        ],
    );
    assert_eq!(sink.live_url().as_deref(), Some(expected_url.as_str()));

    // Keep an active gRPC client connected to Suite A while starting Suite B on
    // the exact same fixed port.
    let handle = re_async::AsyncRuntimeHandle::new_native(rt.handle().clone());
    let active_client = read_relay_stream(&handle, parse_relay_uri(&expected_url));
    let mut ea_wire = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        match active_client.recv_timeout(Duration::from_millis(200)) {
            Ok(msg) => {
                if let Some(data) = msg.into_data() {
                    ea_wire.push(format!("{data:?}"));
                }
            }
            Err(_) if !ea_wire.is_empty() => break,
            Err(_) => {}
        }
    }
    assert!(active_client.is_connected(), "Suite A client connected");
    assert_all_wire_blueprints_default_not_active(&ea_wire);
    assert!(
        ea_wire
            .iter()
            .any(|m| m.contains("entity_path: /metrics/ea/best_fitness/sphere/gen/0")),
        "EA metric must arrive over gRPC"
    );

    let ea_bp = common::read_blueprint(&common::blueprint_file(dir.path(), ea_run_id, "gen"));
    assert_eq!(ea_bp.timeline.as_deref(), Some("generation"));
    common::assert_views_match_data(&ea_bp, &dir.path().join(ea_run_id));

    // Suite B (CoEA) on the SAME `RerunSink` and SAME `fixed_port`.
    run_single_gen_suite(
        &mut sink,
        "coea-live",
        "0000000000001007",
        "arena",
        &[
            ("coea/binding_fitness", 0.8),
            ("coea/best_fitness_a", 0.9),
            ("coea/best_fitness_b", 0.7),
        ],
    );
    assert_eq!(sink.live_url().as_deref(), Some(expected_url.as_str()));
    drop(active_client);

    let (coea_wire, coea_connected) = drain_grpc_messages(
        &rt,
        &expected_url,
        Duration::from_millis(200),
        Duration::from_secs(3),
    );
    assert!(coea_connected);
    assert_all_wire_blueprints_default_not_active(&coea_wire);
    assert!(
        coea_wire
            .iter()
            .any(|m| m.contains("entity_path: /metrics/coea/binding_fitness/arena/gen/0")),
        "CoEA metric must arrive over gRPC"
    );

    // Drop `sink` and immediately start a second `RerunSink` on `fixed_port`.
    drop(sink);
    let mut sink2 = RerunSink::new(
        RerunConfig::new(dir.path(), "second").with_live(LiveConfig::new().with_port(fixed_port)),
    )
    .expect("second sink");
    run_two_trial_episodic_suite(&mut sink2, "0000000000001008", "env", false);
    assert_eq!(sink2.live_url().as_deref(), Some(expected_url.as_str()));
    drop(sink2);

    // Child process check for `RERUN=off`.
    let exe = std::env::current_exe().expect("current test binary");
    let status = Command::new(&exe)
        .args(["--exact", "live_rerun_off_child_runner", "--nocapture"])
        .env("RERUN", "off")
        .env("RLEVO_LIVE_RERUN_OFF_CHILD", "1")
        .status()
        .expect("spawn RERUN=off child");
    assert!(status.success(), "RERUN=off child check failed");
}
