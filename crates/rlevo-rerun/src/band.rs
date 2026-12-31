//! The cross-seed band: the mean of one series across a run's seeds, and
//! their spread about it.
//!
//! A series here is one environment's one metric under one phase, and a
//! seed's part of it is that trial's `(time, value)` rows. The arithmetic is
//! kept apart from writing the band ([`crate::sink`] does that), so it is
//! tested without a file.
//!
//! - **On a grid** ([`on_grid`]), for an episodic trial's series, which are
//!   on `step`. Seeds end their episodes at different steps, so no two
//!   seeds' rows need share a time. Each seed is read at a grid of steps by
//!   linear interpolation between its rows on either side, which is what
//!   the viewer draws between them, so the band's mean at a step is the
//!   mean of the lines on the screen there. The grid covers only the span
//!   every seed of the series covers, so every point has every one of
//!   them.
//! - **Aligned** ([`aligned`]), for a generation trial's series, which are
//!   on `generation`. Generation `g` is the same point in every seed's run,
//!   so values are averaged as they stand, at the generations every seed
//!   has.
//!
//! The spread is the population standard deviation (divided by `n`, as
//! numpy's default is). A seed's rows are cleaned first: non-finite values
//! are dropped, and of several rows at one time the last logged is kept.
//! Sums run in the order the seeds are given, so a band is the same bit for
//! bit however its trials were scheduled.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use rerun::{EntityPath, EntityPathPart, RecordingStream};

use crate::frame;
use crate::trial::{
    FNV1A_OFFSET, Kept, Rows, SeriesKey, TrialKind, fnv1a_64, metric_label_root,
    open_recording_stream,
};

/// Each series, and each trial's rows of it, by trial index.
type BySeries = BTreeMap<SeriesKey, BTreeMap<usize, Rows>>;

/// The most rows a trial keeps of one series: 1 MiB of them.
pub(crate) const KEPT_ROWS: usize = 1 << 16;

/// One series' rows as a trial keeps them, so a trial's memory stays
/// bounded however long it runs. Every row is kept until there are
/// [`KEPT_ROWS`]; then every second, then every fourth, and so on, evenly
/// by the order rows were logged. The last row logged is always kept, so
/// the series' span is whole.
#[derive(Debug)]
pub(crate) struct Thinned {
    rows: Rows,
    /// A row is kept when its index among all rows logged is a multiple of
    /// this.
    stride: u64,
    /// Rows logged so far.
    seen: u64,
    /// The last row logged, when it was not kept.
    tail: Option<(i64, f64)>,
}

impl Thinned {
    pub(crate) fn new() -> Self {
        Self {
            rows: Vec::new(),
            stride: 1,
            seen: 0,
            tail: None,
        }
    }

    pub(crate) fn push(&mut self, row: (i64, f64)) {
        let keep = self.seen.is_multiple_of(self.stride);
        self.seen += 1;
        if !keep {
            self.tail = Some(row);
            return;
        }
        self.rows.push(row);
        self.tail = None;
        if self.rows.len() >= KEPT_ROWS {
            // The rows kept are those whose index is a multiple of the
            // stride; every other one of them is a multiple of twice it.
            let mut index = 0_usize;
            self.rows.retain(|_| {
                index += 1;
                index % 2 == 1
            });
            self.stride *= 2;
            // `KEPT_ROWS` is even, so this row, the last, was dropped.
            self.tail = Some(row);
        }
    }

    /// The rows kept, the last row logged among them.
    pub(crate) fn into_rows(mut self) -> Rows {
        self.rows.extend(self.tail);
        self.rows
    }
}

/// What one environment's trials kept for its band, gathered as each
/// trial's file is written.
#[derive(Debug, Default)]
pub(crate) struct EnvSeries {
    /// The trials of the environment this process recorded.
    pub(crate) recorded: BTreeSet<usize>,
    /// Those that errored, which the band leaves out.
    pub(crate) errored: BTreeSet<usize>,
    /// Each metric and phase, and each trial's rows of it, by trial index.
    pub(crate) series: BySeries,
}

impl EnvSeries {
    /// Adds a trial's kept series.
    pub(crate) fn add(&mut self, trial_idx: usize, errored: bool, kept: Kept) {
        self.recorded.insert(trial_idx);
        if errored {
            self.errored.insert(trial_idx);
        }
        for (key, rows) in kept {
            self.series.entry(key).or_default().insert(trial_idx, rows);
        }
    }
}

/// The most steps a series' grid has. Fewer when its span is shorter.
pub(crate) const GRID_POINTS: usize = 200;

/// One point of a band: the mean across seeds at a time, and their
/// population standard deviation about it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Point {
    pub(crate) at: i64,
    pub(crate) mean: f64,
    pub(crate) sd: f64,
}

/// A seed's rows with non-finite values dropped, in time order, keeping the
/// last row logged at each time.
fn clean(rows: &[(i64, f64)]) -> Vec<(i64, f64)> {
    let mut rows: Vec<(i64, f64)> = rows.iter().copied().filter(|r| r.1.is_finite()).collect();
    // Stable, so rows at one time stay in the order they were logged.
    rows.sort_by_key(|r| r.0);
    let mut kept: Vec<(i64, f64)> = Vec::with_capacity(rows.len());
    for row in rows {
        match kept.last_mut() {
            Some(last) if last.0 == row.0 => *last = row,
            _ => kept.push(row),
        }
    }
    kept
}

/// The seeds that have a finite value, cleaned, in the order given.
fn cleaned<S: AsRef<[(i64, f64)]>>(seeds: &[S]) -> Vec<Vec<(i64, f64)>> {
    seeds
        .iter()
        .map(|rows| clean(rows.as_ref()))
        .filter(|rows| !rows.is_empty())
        .collect()
}

/// The mean of `values` and their population standard deviation, summed in
/// order.
#[allow(clippy::cast_precision_loss, reason = "a seed count is far below 2^53")]
fn spread(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, var.sqrt())
}

/// Up to `points` integer steps from `start` to `end`, both included,
/// evenly spaced and each rounded to the nearest step, with duplicates
/// removed.
fn grid(start: i64, end: i64, points: usize) -> Vec<i64> {
    if points == 0 || start > end {
        return Vec::new();
    }
    if points == 1 || start == end {
        return vec![start];
    }
    let span = i128::from(end) - i128::from(start);
    let gaps = (points - 1) as i128;
    let mut steps: Vec<i64> = Vec::with_capacity(points);
    for k in 0..points as i128 {
        // Rounded to the nearest; within `start..=end`, so it fits.
        let offset = (k * span + gaps / 2) / gaps;
        let step = i64::try_from(i128::from(start) + offset).unwrap_or(end);
        if steps.last() != Some(&step) {
            steps.push(step);
        }
    }
    steps
}

/// A cleaned seed's value at `at`, which lies within its rows' span: its
/// row there, or the line between its rows on either side.
#[allow(clippy::cast_precision_loss, reason = "a step is far below 2^53")]
fn read_at(rows: &[(i64, f64)], at: i64) -> f64 {
    let after = rows.partition_point(|r| r.0 < at);
    let (t1, v1) = rows[after];
    if t1 == at {
        return v1;
    }
    let (t0, v0) = rows[after - 1];
    let fraction = (at - t0) as f64 / (t1 - t0) as f64;
    v0 + (v1 - v0) * fraction
}

/// The band of an episodic series: each seed read at a grid of at most
/// `points` steps over the span every seed covers, from the latest of their
/// first steps to the earliest of their last. Empty for fewer than two
/// seeds with a finite value, or when their spans do not overlap.
pub(crate) fn on_grid<S: AsRef<[(i64, f64)]>>(seeds: &[S], points: usize) -> Vec<Point> {
    let seeds = cleaned(seeds);
    if seeds.len() < 2 {
        return Vec::new();
    }
    let start = seeds.iter().map(|rows| rows[0].0).max().unwrap_or(0);
    let end = seeds
        .iter()
        .map(|rows| rows[rows.len() - 1].0)
        .min()
        .unwrap_or(0);
    let mut values = Vec::with_capacity(seeds.len());
    grid(start, end, points)
        .into_iter()
        .map(|at| {
            values.clear();
            values.extend(seeds.iter().map(|rows| read_at(rows, at)));
            let (mean, sd) = spread(&values);
            Point { at, mean, sd }
        })
        .collect()
}

/// The band of a generation series: at each generation every seed has, the
/// mean of their values there. Empty for fewer than two seeds with a finite
/// value.
pub(crate) fn aligned<S: AsRef<[(i64, f64)]>>(seeds: &[S]) -> Vec<Point> {
    let seeds = cleaned(seeds);
    if seeds.len() < 2 {
        return Vec::new();
    }
    let mut values = Vec::with_capacity(seeds.len());
    seeds[0]
        .iter()
        .filter_map(|&(at, _)| {
            values.clear();
            for rows in &seeds {
                let i = rows.partition_point(|r| r.0 < at);
                match rows.get(i) {
                    Some(&(t, v)) if t == at => values.push(v),
                    _ => return None,
                }
            }
            let (mean, sd) = spread(&values);
            Some(Point { at, mean, sd })
        })
        .collect()
}

/// Alpha channel for cross-seed standard-deviation envelope bounds (`lo`/`hi`)
/// so spread curves remain subordinate to the full-opacity `mean` line when
/// multiple runs overlay.
pub(crate) const BOUND_ALPHA: u8 = 110;

/// The band's three series below a label's root, each its path's last part,
/// line width, and alpha channel. All three share one RGB hue derived from
/// the run label; `mean` is full opacity and wider, `lo`/`hi` are thinner
/// and translucent.
const LINES: [(&str, f32, u8); 3] = [
    ("mean", 2.5, 255),
    ("lo", 1.0, BOUND_ALPHA),
    ("hi", 1.0, BOUND_ALPHA),
];

/// Deterministic band hue derived from `label`, one of the palette's ten,
/// so overlaid runs with different run labels usually differ in colour. Two
/// labels can land on one hue; the legend, which names each line by its
/// label, is what always tells them apart.
pub(crate) fn label_colour(label: &str) -> rerun::Color {
    // SplitMix64 finalizer gives strong bit avalanche on short labels like
    // `"ppo"` vs `"sac"` before taking modulo 10.
    let mut z = fnv1a_64(FNV1A_OFFSET, &[label]);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let index = usize::try_from(z % 10).unwrap_or(0);
    frame::colour(index)
}

/// One environment's band file, and what it says about the band.
#[derive(Debug)]
pub(crate) struct BandFile<'a> {
    pub(crate) kind: TrialKind,
    pub(crate) app_id: &'a str,
    pub(crate) run_id: &'a str,
    pub(crate) label: &'a str,
    pub(crate) env_name: &'a str,
    pub(crate) env_id: &'a str,
    /// The trials the band may average: those not left out. A series
    /// averages those of them that logged it ([`Band::seeds`]).
    pub(crate) seeds: usize,
    /// The trials it leaves out because they errored.
    pub(crate) left_out: usize,
}

/// One series' band: its metric, its phase, the number of seeds it
/// averages, and its points.
#[derive(Debug)]
pub(crate) struct Band<'a> {
    pub(crate) metric: &'a str,
    pub(crate) phase: Option<&'static str>,
    pub(crate) seeds: usize,
    pub(crate) points: Vec<Point>,
}

/// The bands of one environment's series in a run of `kind`: each series on
/// the kind's band timeline that two or more of the `included` trials gave
/// a finite value, averaged over those trials. A series on another timeline
/// (an update in a generation trial is on `step`) has no band.
pub(crate) fn env_bands<'a>(
    env: &'a EnvSeries,
    included: &[usize],
    kind: TrialKind,
) -> Vec<Band<'a>> {
    let timeline = kind.band_timeline();
    env.series
        .iter()
        .filter(|((_, _, on), _)| *on == timeline)
        .filter_map(|((metric, phase, _), by_trial)| {
            let seeds: Vec<&[(i64, f64)]> = included
                .iter()
                .filter_map(|trial| by_trial.get(trial).map(Vec::as_slice))
                .collect();
            let points = match kind {
                TrialKind::Episodic => on_grid(&seeds, GRID_POINTS),
                TrialKind::Generation => aligned(&seeds),
            };
            let finite = seeds
                .iter()
                .filter(|rows| rows.iter().any(|r| r.1.is_finite()))
                .count();
            (!points.is_empty()).then_some(Band {
                metric: metric.as_str(),
                phase: *phase,
                seeds: finite,
                points,
            })
        })
        .collect()
}

/// `/metrics/<metric>[/<phase>]/<env>/<label>/band/<line>`: inside the view
/// rooted at the metric's origin (`/metrics/<metric>[/<phase>]/<env>`),
/// grouped under the run label beside its trials' numeric indices.
pub(crate) fn line_path(
    env_name: &str,
    label: &str,
    metric: &str,
    phase: Option<&str>,
    line: &str,
) -> EntityPath {
    metric_label_root(env_name, label, metric, phase).join(&EntityPath::new(vec![
        EntityPathPart::new("band"),
        EntityPathPart::new(line),
    ]))
}

/// Writes `bands` to `path`, a recording under the run's application ID and
/// recording ID, so the viewer merges it into the run. Returns how many log
/// calls rerun refused.
///
/// # Errors
///
/// When the file cannot be opened.
pub(crate) fn write(
    path: &Path,
    file: &BandFile<'_>,
    bands: &[Band<'_>],
    #[cfg(feature = "live")] live: Option<&crate::live::SharedLiveSink>,
) -> Result<u64, rerun::RecordingStreamError> {
    let stream = open_recording_stream(
        file.app_id,
        file.run_id,
        path,
        #[cfg(feature = "live")]
        live,
    )?;
    // The wall clock would make two runs of one seed differ.
    stream.set_log_time_enabled(false);
    let timeline = file.kind.band_timeline();
    let [r, g, b, _] = label_colour(file.label).to_array();
    let mut refused = 0_u64;
    let mut check = |ok: bool| {
        if !ok {
            refused += 1;
        }
    };
    for band in bands {
        for (line, width, alpha) in LINES {
            let entity = line_path(file.env_name, file.label, band.metric, band.phase, line);
            let name = match line {
                "mean" => format!("{} mean ({} seeds)", file.label, band.seeds),
                "lo" => format!("{} − sd", file.label),
                _ => format!("{} + sd", file.label),
            };
            let colour = rerun::Color::from_unmultiplied_rgba(r, g, b, alpha);
            let style = rerun::SeriesLines::new()
                .with_colors([colour])
                .with_widths([width])
                .with_names([name])
                .with_aggregation_policy(rerun::components::AggregationPolicy::MinMax);
            check(stream.log_static(entity.clone(), &style).is_ok());
            for point in &band.points {
                let value = match line {
                    "mean" => point.mean,
                    "lo" => point.mean - point.sd,
                    _ => point.mean + point.sd,
                };
                log_at(&stream, &entity, timeline, point.at, value, &mut check);
            }
        }
    }
    let facts = [
        ("run_id", file.run_id.to_string()),
        ("run_label", file.label.to_string()),
        ("env_id", file.env_id.to_string()),
        ("band_seeds", file.seeds.to_string()),
        ("band_left_out", file.left_out.to_string()),
    ];
    let mut values = rerun::AnyValues::default();
    for (name, value) in facts {
        values = values.with_component::<rerun::components::Text>(name, [value]);
    }
    // Under a name of the band's own, as a trial's are under the trial's.
    let properties = EntityPath::properties().join(&EntityPath::new(vec![
        EntityPathPart::new("band"),
        EntityPathPart::new(file.env_name),
        EntityPathPart::new(file.label),
    ]));
    check(stream.log_static(properties, &values).is_ok());
    check(stream.flush_blocking().is_ok());
    Ok(refused)
}

/// Logs `value` at `entity` at exactly `at` on `timeline`. rerun keeps the
/// current time per thread and recording ID, and the trials share the ID,
/// so it is cleared and set immediately before the call.
fn log_at(
    stream: &RecordingStream,
    entity: &EntityPath,
    timeline: &'static str,
    at: i64,
    value: f64,
    check: &mut impl FnMut(bool),
) {
    stream.reset_time();
    stream.set_time_sequence(timeline, at);
    check(
        stream
            .log(entity.clone(), &rerun::Scalars::single(value))
            .is_ok(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-12
    }

    /// Three seeds with no time in common. At step 5 seed a is halfway from
    /// 0 to 10, seed b a quarter of the way from 4 to 8, seed c at its row:
    /// 5, 5 and 2, so a mean of 4 and a population variance of 2.
    #[test]
    fn a_grid_step_between_rows_is_the_mean_of_the_lines() {
        let seeds = vec![
            vec![(0, 0.0), (10, 10.0)],
            vec![(4, 4.0), (8, 8.0), (12, 0.0)],
            vec![(2, 0.0), (5, 2.0), (9, 2.0)],
        ];
        // Span 4..=9; six points land on every step.
        let band = on_grid(&seeds, 6);
        assert_eq!(
            band.iter().map(|p| p.at).collect::<Vec<_>>(),
            [4, 5, 6, 7, 8, 9]
        );
        let at5 = band[1];
        assert!(close(at5.mean, 4.0), "{at5:?}");
        assert!(close(at5.sd, 2.0_f64.sqrt()), "{at5:?}");
    }

    /// From the latest first step to the earliest last.
    #[test]
    fn the_grid_spans_what_every_seed_covers() {
        let seeds = vec![vec![(0, 1.0), (100, 1.0)], vec![(30, 3.0), (70, 3.0)]];
        let band = on_grid(&seeds, GRID_POINTS);
        assert_eq!(band.first().map(|p| p.at), Some(30));
        assert_eq!(band.last().map(|p| p.at), Some(70));
        assert!(band.iter().all(|p| close(p.mean, 2.0) && close(p.sd, 1.0)));
    }

    #[test]
    fn seeds_that_do_not_overlap_have_no_band() {
        let seeds = vec![vec![(0, 1.0), (10, 1.0)], vec![(11, 3.0), (20, 3.0)]];
        assert_eq!(on_grid(&seeds, GRID_POINTS), Vec::<Point>::new());
    }

    #[test]
    fn of_two_rows_at_one_step_the_last_is_kept() {
        let seeds = vec![vec![(0, 1.0), (0, 5.0)], vec![(0, 3.0)]];
        let band = on_grid(&seeds, GRID_POINTS);
        assert_eq!(band.len(), 1, "a span of one step is one point");
        assert!(close(band[0].mean, 4.0), "{band:?}");
    }

    /// A `NaN` row is dropped, and the line runs between its neighbours.
    #[test]
    fn a_non_finite_row_is_bridged() {
        let seeds = vec![
            vec![(0, 0.0), (5, f64::NAN), (10, 10.0)],
            vec![(0, 0.0), (10, 10.0)],
        ];
        let band = on_grid(&seeds, 11);
        let at5 = band.iter().find(|p| p.at == 5).expect("a point at 5");
        assert!(close(at5.mean, 5.0) && close(at5.sd, 0.0), "{at5:?}");
    }

    #[test]
    fn one_seed_has_no_band() {
        assert_eq!(
            on_grid(&[vec![(0, 1.0), (5, 2.0)]], GRID_POINTS),
            Vec::<Point>::new()
        );
        assert_eq!(aligned(&[vec![(1, 1.0)]]), Vec::<Point>::new());
        // A seed with no finite value is no seed.
        let seeds = vec![vec![(0, 1.0)], vec![(0, f64::NAN)]];
        assert_eq!(on_grid(&seeds, GRID_POINTS), Vec::<Point>::new());
        assert_eq!(aligned(&seeds), Vec::<Point>::new());
    }

    /// At most the cap, both ends included, no step twice.
    #[test]
    fn the_grid_has_at_most_its_points_and_no_duplicates() {
        let long = grid(0, 10_000, GRID_POINTS);
        assert_eq!(long.len(), GRID_POINTS);
        assert_eq!((long[0], long[GRID_POINTS - 1]), (0, 10_000));
        let short = grid(3, 50, GRID_POINTS);
        assert_eq!(short, (3..=50).collect::<Vec<_>>());
        for g in [&long, &short] {
            assert!(g.windows(2).all(|w| w[0] < w[1]), "{g:?}");
        }
        // Each step rounded to the nearest: 10/3 and 20/3 are 3 and 7.
        assert_eq!(grid(0, 10, 4), [0, 3, 7, 10]);
        assert_eq!(grid(7, 7, GRID_POINTS), [7]);
        assert_eq!(grid(8, 7, GRID_POINTS), Vec::<i64>::new());
        let wide = grid(i64::MIN, i64::MAX, 3);
        assert_eq!((wide[0], wide[2]), (i64::MIN, i64::MAX));
    }

    #[test]
    fn the_spread_is_the_population_standard_deviation() {
        let (mean, sd) = spread(&[1.0, 2.0, 3.0]);
        assert!(close(mean, 2.0));
        assert!(close(sd, (2.0_f64 / 3.0).sqrt()));
    }

    #[test]
    fn generations_align_and_one_a_seed_lacks_is_no_point() {
        let seeds = vec![
            vec![(1, 1.0), (2, 2.0), (3, 3.0)],
            vec![(1, 3.0), (3, 5.0)],
            vec![(1, 5.0), (2, 4.0), (3, 7.0)],
        ];
        let band = aligned(&seeds);
        assert_eq!(band.iter().map(|p| p.at).collect::<Vec<_>>(), [1, 3]);
        assert!(close(band[0].mean, 3.0));
        assert!(close(band[1].mean, 5.0));
        assert!(close(band[1].sd, (8.0_f64 / 3.0).sqrt()));
    }

    /// A long series is thinned evenly, keeps its first and last rows, and
    /// never holds more than the cap.
    #[test]
    fn a_long_series_is_thinned_evenly_and_keeps_its_ends() {
        let mut series = Thinned::new();
        // Not a multiple of the final stride, 4, so the last row is a tail.
        let logged = 3 * KEPT_ROWS + 6;
        let mut most = 0;
        for i in 0..logged {
            let i = i64::try_from(i).expect("small");
            series.push((i, 0.0));
            most = most.max(series.rows.len());
        }
        assert!(most < KEPT_ROWS, "{most}");
        let rows = series.into_rows();
        let last = i64::try_from(logged - 1).expect("small");
        assert_eq!(rows.first().map(|r| r.0), Some(0));
        assert_eq!(rows.last().map(|r| r.0), Some(last));
        let gaps: Vec<i64> = rows.windows(2).map(|w| w[1].0 - w[0].0).collect();
        let body = &gaps[..gaps.len() - 1];
        assert!(
            body.iter().all(|g| *g == body[0]),
            "uneven: {:?}",
            &body[..4]
        );
        assert_eq!(body[0], 4, "thinned twice");
        // A short one is kept whole.
        let mut short = Thinned::new();
        for i in 0..10 {
            short.push((i, 1.0));
        }
        assert_eq!(short.into_rows().len(), 10);
    }

    /// A series' name and timeline, and each trial's rows of it.
    type Given<'a> = ((&'a str, &'static str), &'a [(usize, Rows)]);

    fn env(series: &[Given<'_>]) -> EnvSeries {
        let mut env = EnvSeries::default();
        for ((name, timeline), trials) in series {
            let by_trial = trials.iter().cloned().collect();
            env.series
                .insert(((*name).to_string(), None, timeline), by_trial);
        }
        env
    }

    /// A generation run bands only its generation series: an update logged
    /// on `step` in it has no band, and the step values are not read as
    /// generations.
    #[test]
    fn a_run_bands_only_its_own_timeline() {
        let rows = vec![(1, 1.0), (2, 2.0)];
        let env = env(&[
            (
                ("ea/best", "generation"),
                &[(0, rows.clone()), (1, rows.clone())],
            ),
            (("rl/loss", "step"), &[(0, rows.clone()), (1, rows.clone())]),
        ]);
        let bands = env_bands(&env, &[0, 1], TrialKind::Generation);
        assert_eq!(
            bands.iter().map(|b| b.metric).collect::<Vec<_>>(),
            ["ea/best"]
        );
        let bands = env_bands(&env, &[0, 1], TrialKind::Episodic);
        assert_eq!(
            bands.iter().map(|b| b.metric).collect::<Vec<_>>(),
            ["rl/loss"]
        );
    }

    /// A series some included trials did not log, or logged only non-finite
    /// values of, says how many it averages.
    #[test]
    fn a_band_counts_the_seeds_it_averages() {
        let good = vec![(0, 1.0), (10, 3.0)];
        let nan = vec![(0, f64::NAN), (10, f64::NAN)];
        let env = env(&[
            (
                ("all", "step"),
                &[(0, good.clone()), (1, good.clone()), (2, good.clone())],
            ),
            (("two", "step"), &[(0, good.clone()), (2, good.clone())]),
            (
                ("diverged", "step"),
                &[(0, good.clone()), (1, good.clone()), (2, nan)],
            ),
        ]);
        let bands = env_bands(&env, &[0, 1, 2], TrialKind::Episodic);
        let seeds: Vec<(&str, usize)> = bands.iter().map(|b| (b.metric, b.seeds)).collect();
        assert_eq!(seeds, [("all", 3), ("diverged", 2), ("two", 2)]);
        // Trials not included count for nothing.
        let bands = env_bands(&env, &[0, 2], TrialKind::Episodic);
        assert!(bands.iter().all(|b| b.seeds <= 2));
    }

    /// The same seeds in another order give the same band: no seed is
    /// special, and the grid comes from all of them.
    #[test]
    fn the_order_of_the_seeds_moves_no_point() {
        let a = vec![(0, 0.1), (7, 0.7), (13, 1.3)];
        let b = vec![(2, 2.0), (9, -1.0), (15, 0.5)];
        let c = vec![(1, 0.3), (6, 0.6), (14, 1.4)];
        let one = on_grid(&[a.clone(), b.clone(), c.clone()], 5);
        let two = on_grid(&[c, a, b], 5);
        assert_eq!(one.len(), two.len());
        for (x, y) in one.iter().zip(&two) {
            assert_eq!(x.at, y.at);
            assert!((x.mean - y.mean).abs() < 1e-12 && (x.sd - y.sd).abs() < 1e-12);
        }
    }

    #[test]
    fn label_colour_is_deterministic_and_distinguishes_common_labels() {
        assert_eq!(label_colour("ppo"), label_colour("ppo"));
        let unique: BTreeSet<[u8; 4]> = ["ppo", "sac", "dqn", "cmaes", "ga"]
            .into_iter()
            .map(|l| label_colour(l).to_array())
            .collect();
        assert!(
            unique.len() >= 3,
            "common algorithm labels should spread across the palette: {unique:?}"
        );
    }
}
