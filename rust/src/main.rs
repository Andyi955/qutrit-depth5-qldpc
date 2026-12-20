use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

// Exact GF(3) arithmetic lookup tables (values in {0, 1, 2}).
const ADD3: [[u8; 3]; 3] = [
    [0, 1, 2],
    [1, 2, 0],
    [2, 0, 1],
];
const SUB3: [[u8; 3]; 3] = [
    [0, 2, 1],
    [1, 0, 2],
    [2, 1, 0],
];
const MUL3: [[u8; 3]; 3] = [
    [0, 0, 0],
    [0, 1, 2],
    [0, 2, 1],
];
const NEG3: [u8; 3] = [0, 2, 1];

#[inline]
fn add3(a: u8, b: u8) -> u8 {
    ADD3[a as usize][b as usize]
}

#[inline]
fn sub3(a: u8, b: u8) -> u8 {
    SUB3[a as usize][b as usize]
}

#[inline]
fn mul3(a: u8, b: u8) -> u8 {
    MUL3[a as usize][b as usize]
}

#[inline]
fn neg3(a: u8) -> u8 {
    NEG3[a as usize]
}

// Log-domain clamp to prevent numerical drift while preserving exact ordering.
const LOG_MIN: f64 = -60.0;
const PROB_FLOOR: f64 = 1e-30;

#[inline]
fn normalize_log3(mut l: [f64; 3]) -> [f64; 3] {
    let m = l[0].max(l[1]).max(l[2]);
    l[0] = (l[0] - m).max(LOG_MIN);
    l[1] = (l[1] - m).max(LOG_MIN);
    l[2] = (l[2] - m).max(LOG_MIN);
    l
}

#[inline]
fn log_to_prob3(l: [f64; 3]) -> [f64; 3] {
    let m = l[0].max(l[1]).max(l[2]);
    let p0 = (l[0] - m).exp();
    let p1 = (l[1] - m).exp();
    let p2 = (l[2] - m).exp();
    let s = p0 + p1 + p2;
    [p0 / s, p1 / s, p2 / s]
}

#[inline]
fn prob_to_log3(p: [f64; 3]) -> [f64; 3] {
    let l = [
        p[0].max(PROB_FLOOR).ln(),
        p[1].max(PROB_FLOOR).ln(),
        p[2].max(PROB_FLOOR).ln(),
    ];
    normalize_log3(l)
}

#[inline]
fn conv3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    let c0 = a[0] * b[0] + a[1] * b[2] + a[2] * b[1];
    let c1 = a[0] * b[1] + a[1] * b[0] + a[2] * b[2];
    let c2 = a[0] * b[2] + a[1] * b[1] + a[2] * b[0];
    let s = c0 + c1 + c2;
    if s > 0.0 {
        [c0 / s, c1 / s, c2 / s]
    } else {
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    }
}

#[derive(Clone, Debug)]
struct Edge {
    var: usize,
    coeff: u8, // in {1, 2}
}

#[derive(Clone, Debug)]
struct TdemModel {
    num_detectors: usize,
    num_faults: usize,
    num_observables: usize,
    priors: Vec<[f64; 3]>,
    log_priors: Vec<[f64; 3]>,
    // Delta negative log-likelihood relative to e = 0: [0, ln(p0/p1), ln(p0/p2)].
    nll_diff: Vec<[f64; 3]>,
    edges: Vec<Edge>,
    check_edges: Vec<Vec<usize>>, // indices into `edges`
    var_edges: Vec<Vec<usize>>,   // indices into `edges`
    var_obs: Vec<Vec<(usize, u8)>>, // (obs_idx, coeff in {1,2})
}

impl TdemModel {
    fn from_components(
        num_detectors: usize,
        num_faults: usize,
        num_observables: usize,
        mut priors: Vec<[f64; 3]>,
        check_entries: Vec<Vec<(usize, u8)>>,
        obs_entries: Vec<Vec<(usize, u8)>>,
    ) -> Result<Self, String> {
        if priors.len() != num_faults
            || check_entries.len() != num_faults
            || obs_entries.len() != num_faults
        {
            return Err("Fault vector length mismatch in TDEM model".to_string());
        }
        let mut log_priors = Vec::with_capacity(num_faults);
        let mut nll_diff = Vec::with_capacity(num_faults);
        for p in &mut priors {
            p[0] = p[0].max(PROB_FLOOR);
            p[1] = p[1].max(PROB_FLOOR);
            p[2] = p[2].max(PROB_FLOOR);
            let s = p[0] + p[1] + p[2];
            p[0] /= s;
            p[1] /= s;
            p[2] /= s;
            let lp = [p[0].ln(), p[1].ln(), p[2].ln()];
            nll_diff.push([0.0, lp[0] - lp[1], lp[0] - lp[2]]);
            log_priors.push(normalize_log3(lp));
        }

        let mut edges = Vec::new();
        let mut check_edges = vec![Vec::new(); num_detectors];
        let mut var_edges = vec![Vec::new(); num_faults];
        for (v, entries) in check_entries.into_iter().enumerate() {
            for (d, c) in entries {
                if d >= num_detectors {
                    return Err(format!("Detector index {} out of range {}", d, num_detectors));
                }
                if c != 1 && c != 2 {
                    return Err(format!("Invalid GF(3) coefficient {} (expected 1 or 2)", c));
                }
                let eid = edges.len();
                edges.push(Edge {
                    var: v,
                    coeff: c,
                });
                check_edges[d].push(eid);
                var_edges[v].push(eid);
            }
        }
        for (v, entries) in obs_entries.iter().enumerate() {
            for &(l, c) in entries {
                if l >= num_observables {
                    return Err(format!(
                        "Observable index {} out of range {} at fault {}",
                        l, num_observables, v
                    ));
                }
                if c != 1 && c != 2 {
                    return Err(format!(
                        "Invalid observable GF(3) coefficient {} at fault {}",
                        c, v
                    ));
                }
            }
        }

        Ok(Self {
            num_detectors,
            num_faults,
            num_observables,
            priors,
            log_priors,
            nll_diff,
            edges,
            check_edges,
            var_edges,
            var_obs: obs_entries,
        })
    }

    fn from_tdem_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let file = File::open(path.as_ref())
            .map_err(|e| format!("Failed to open TDEM file {:?}: {}", path.as_ref(), e))?;
        let reader = BufReader::new(file);
        let mut saw_header = false;
        let mut num_detectors: Option<usize> = None;
        let mut num_faults: Option<usize> = None;
        let mut num_observables: Option<usize> = None;
        let mut priors: Vec<[f64; 3]> = Vec::new();
        let mut check_entries: Vec<Vec<(usize, u8)>> = Vec::new();
        let mut obs_entries: Vec<Vec<(usize, u8)>> = Vec::new();

        for (lineno, line_res) in reader.lines().enumerate() {
            let line = line_res.map_err(|e| format!("Read error line {}: {}", lineno + 1, e))?;
            let line = line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let toks: Vec<&str> = line.split_whitespace().collect();
            match toks[0] {
                "TDEM" => {
                    if toks.len() != 2 || toks[1] != "1" {
                        return Err(format!("Unsupported TDEM header on line {}", lineno + 1));
                    }
                    saw_header = true;
                }
                "num_detectors" => {
                    if toks.len() != 2 {
                        return Err(format!("Bad num_detectors on line {}", lineno + 1));
                    }
                    num_detectors = Some(
                        toks[1]
                            .parse()
                            .map_err(|_| format!("Bad integer on line {}", lineno + 1))?,
                    );
                }
                "num_faults" => {
                    if toks.len() != 2 {
                        return Err(format!("Bad num_faults on line {}", lineno + 1));
                    }
                    let nf: usize = toks[1]
                        .parse()
                        .map_err(|_| format!("Bad integer on line {}", lineno + 1))?;
                    num_faults = Some(nf);
                    priors.reserve(nf);
                    check_entries.reserve(nf);
                    obs_entries.reserve(nf);
                }
                "num_observables" => {
                    if toks.len() != 2 {
                        return Err(format!("Bad num_observables on line {}", lineno + 1));
                    }
                    num_observables = Some(
                        toks[1]
                            .parse()
                            .map_err(|_| format!("Bad integer on line {}", lineno + 1))?,
                    );
                }
                "fault" => {
                    if toks.len() < 4 {
                        return Err(format!("Bad fault line {}", lineno + 1));
                    }
                    let p0: f64 = toks[1]
                        .parse()
                        .map_err(|_| format!("Bad p0 on line {}", lineno + 1))?;
                    let p1: f64 = toks[2]
                        .parse()
                        .map_err(|_| format!("Bad p1 on line {}", lineno + 1))?;
                    let p2: f64 = toks[3]
                        .parse()
                        .map_err(|_| format!("Bad p2 on line {}", lineno + 1))?;
                    let mut ce = Vec::new();
                    let mut oe = Vec::new();
                    for &tok in &toks[4..] {
                        if let Some(rest) = tok.strip_prefix('D') {
                            let (idx_s, c_s) = rest
                                .split_once(':')
                                .ok_or_else(|| format!("Bad D token '{}' line {}", tok, lineno + 1))?;
                            let idx: usize = idx_s
                                .parse()
                                .map_err(|_| format!("Bad D idx '{}' line {}", tok, lineno + 1))?;
                            let c: u8 = c_s
                                .parse()
                                .map_err(|_| format!("Bad D coeff '{}' line {}", tok, lineno + 1))?;
                            let c = c % 3;
                            if c != 0 {
                                ce.push((idx, c));
                            }
                        } else if let Some(rest) = tok.strip_prefix('L') {
                            let (idx_s, c_s) = rest
                                .split_once(':')
                                .ok_or_else(|| format!("Bad L token '{}' line {}", tok, lineno + 1))?;
                            let idx: usize = idx_s
                                .parse()
                                .map_err(|_| format!("Bad L idx '{}' line {}", tok, lineno + 1))?;
                            let c: u8 = c_s
                                .parse()
                                .map_err(|_| format!("Bad L coeff '{}' line {}", tok, lineno + 1))?;
                            let c = c % 3;
                            if c != 0 {
                                oe.push((idx, c));
                            }
                        } else {
                            return Err(format!("Unknown token '{}' on line {}", tok, lineno + 1));
                        }
                    }
                    // Combine duplicate detector/observable entries on the same fault line mod 3.
                    let ce = combine_mod3(ce);
                    let oe = combine_mod3(oe);
                    priors.push([p0, p1, p2]);
                    check_entries.push(ce);
                    obs_entries.push(oe);
                }
                other => {
                    return Err(format!("Unknown directive '{}' on line {}", other, lineno + 1));
                }
            }
        }

        if !saw_header {
            return Err("Missing 'TDEM 1' header".to_string());
        }
        let m = num_detectors.ok_or("Missing num_detectors")?;
        let n = num_faults.unwrap_or(priors.len());
        let k = num_observables.ok_or("Missing num_observables")?;
        if priors.len() != n {
            return Err(format!(
                "Declared num_faults={} but parsed {} fault lines",
                n,
                priors.len()
            ));
        }
        Self::from_components(m, n, k, priors, check_entries, obs_entries)
    }

    fn check_syndrome(&self, err: &[u8], syn: &[u8]) -> bool {
        for (i, eids) in self.check_edges.iter().enumerate() {
            let mut acc = 0u8;
            for &eid in eids {
                let e = &self.edges[eid];
                let ev = err[e.var];
                if ev != 0 {
                    acc = add3(acc, mul3(e.coeff, ev));
                }
            }
            if acc != syn[i] {
                return false;
            }
        }
        true
    }

    fn compute_observables(&self, err: &[u8], out: &mut [u8]) {
        out.fill(0);
        for (v, &ev) in err.iter().enumerate() {
            if ev == 0 {
                continue;
            }
            for &(l, c) in &self.var_obs[v] {
                out[l] = add3(out[l], mul3(c, ev));
            }
        }
    }
}

fn combine_mod3(mut entries: Vec<(usize, u8)>) -> Vec<(usize, u8)> {
    if entries.len() <= 1 {
        return entries;
    }
    entries.sort_by_key(|&(i, _)| i);
    let mut out: Vec<(usize, u8)> = Vec::with_capacity(entries.len());
    for (i, c) in entries {
        if let Some(last) = out.last_mut() {
            if last.0 == i {
                last.1 = add3(last.1, c);
                continue;
            }
        }
        out.push((i, c));
    }
    out.retain(|&(_, c)| c != 0);
    out
}

#[derive(Clone, Debug)]
struct DecodeConfig {
    bp_iters: usize,
    damp: f64,
    osd_order: usize,
    osd_w: usize,
    force_osd: bool,
}

impl Default for DecodeConfig {
    fn default() -> Self {
        Self {
            bp_iters: 50,
            damp: 0.85,
            osd_order: 2,
            osd_w: 20,
            force_osd: false,
        }
    }
}

#[derive(Clone, Debug)]
struct DecodeResult {
    error: Vec<u8>,
    converged: bool,
    osd_used: bool,
    iters: usize,
    syndrome_ok: bool,
}

/// Bit-sliced GF(3) row vector: for each lane k, (b1, b2) represents:
/// 0 -> (0, 0), 1 -> (1, 0), 2 -> (0, 1). Never (1, 1).
#[derive(Clone)]
struct Gf3Row {
    b1: Vec<u64>,
    b2: Vec<u64>,
}

impl Gf3Row {
    fn zeros(n_chunks: usize) -> Self {
        Self {
            b1: vec![0u64; n_chunks],
            b2: vec![0u64; n_chunks],
        }
    }

    #[inline]
    fn get(&self, col: usize) -> u8 {
        let w = col >> 6;
        let bit = 1u64 << (col & 63);
        if (self.b1[w] & bit) != 0 {
            1
        } else if (self.b2[w] & bit) != 0 {
            2
        } else {
            0
        }
    }

    #[inline]
    fn set(&mut self, col: usize, val: u8) {
        let w = col >> 6;
        let bit = 1u64 << (col & 63);
        let mask = !bit;
        self.b1[w] &= mask;
        self.b2[w] &= mask;
        if val == 1 {
            self.b1[w] |= bit;
        } else if val == 2 {
            self.b2[w] |= bit;
        }
    }

    #[inline]
    fn scale2_in_place(&mut self, start_chunk: usize) {
        let n = self.b1.len();
        for w in start_chunk..n {
            std::mem::swap(&mut self.b1[w], &mut self.b2[w]);
        }
    }

    /// self += coeff * other (mod 3), for coeff in {1, 2}, starting at start_chunk.
    #[inline]
    fn add_mul_from(&mut self, other: &Gf3Row, coeff: u8, start_chunk: usize) {
        let n = self.b1.len();
        if coeff == 1 {
            for w in start_chunk..n {
                let a1 = self.b1[w];
                let a2 = self.b2[w];
                let x1 = other.b1[w];
                let x2 = other.b2[w];
                let a0 = !(a1 | a2);
                let x0 = !(x1 | x2);
                self.b1[w] = (a0 & x1) | (a1 & x0) | (a2 & x2);
                self.b2[w] = (a0 & x2) | (a2 & x0) | (a1 & x1);
            }
        } else {
            // coeff == 2: swap other's (b1, b2)
            for w in start_chunk..n {
                let a1 = self.b1[w];
                let a2 = self.b2[w];
                let x1 = other.b2[w];
                let x2 = other.b1[w];
                let a0 = !(a1 | a2);
                let x0 = !(x1 | x2);
                self.b1[w] = (a0 & x1) | (a1 & x0) | (a2 & x2);
                self.b2[w] = (a0 & x2) | (a2 & x0) | (a1 & x1);
            }
        }
    }
}

/// Reusable workspace so multi-shot decoding avoids repeated allocations.
struct DecoderScratch {
    log_r: Vec<[f64; 3]>,
    log_b: Vec<[f64; 3]>,
    prefix: Vec<[f64; 3]>,
    suffix: Vec<[f64; 3]>,
    u_msgs: Vec<[f64; 3]>,
    err: Vec<u8>,
    log_priors: Vec<[f64; 3]>,
    nll_diff: Vec<[f64; 3]>,
    col_order: Vec<usize>,
    col_pos: Vec<usize>,
    p0_post: Vec<f64>,
    p0_prior: Vec<f64>,
    syn_buf: Vec<u8>,
}

impl DecoderScratch {
    fn new(model: &TdemModel) -> Self {
        let max_deg = model
            .check_edges
            .iter()
            .map(|c| c.len())
            .max()
            .unwrap_or(0)
            .max(1);
        let n = model.num_faults;
        let m = model.num_detectors;
        Self {
            log_r: vec![[0.0; 3]; model.edges.len()],
            log_b: vec![[0.0; 3]; n],
            prefix: vec![[0.0; 3]; max_deg + 1],
            suffix: vec![[0.0; 3]; max_deg + 1],
            u_msgs: vec![[0.0; 3]; max_deg],
            err: vec![0u8; n],
            log_priors: vec![[0.0; 3]; n],
            nll_diff: vec![[0.0; 3]; n],
            col_order: (0..n).collect(),
            col_pos: vec![0usize; n],
            p0_post: vec![0.0; n],
            p0_prior: vec![0.0; n],
            syn_buf: vec![0u8; m],
        }
    }

    fn decode_shot(
        &mut self,
        model: &TdemModel,
        syndrome: &[u8],
        erasures: Option<&[u8]>,
        cfg: &DecodeConfig,
    ) -> DecodeResult {
        let n = model.num_faults;
        let m = model.num_detectors;

        // Trivial all-zero syndrome shortcut.
        if syndrome.iter().all(|&s| s == 0) {
            self.err.fill(0);
            return DecodeResult {
                error: self.err.clone(),
                converged: true,
                osd_used: false,
                iters: 0,
                syndrome_ok: true,
            };
        }

        // Load effective per-shot priors (handling heralded erasures cleanly).
        for j in 0..n {
            if let Some(er) = erasures {
                if er[j] != 0 {
                    self.log_priors[j] = [0.0, 0.0, 0.0];
                    self.nll_diff[j] = [0.0, 0.0, 0.0];
                    self.p0_prior[j] = 1.0 / 3.0;
                    continue;
                }
            }
            self.log_priors[j] = model.log_priors[j];
            self.nll_diff[j] = model.nll_diff[j];
            self.p0_prior[j] = model.priors[j][0];
        }

        // Initialize exact log-domain serial sum-product BP.
        for lr in &mut self.log_r {
            *lr = [0.0, 0.0, 0.0];
        }
        self.log_b.copy_from_slice(&self.log_priors);

        let mut converged = false;
        let mut iters_done = 0usize;
        let alpha = cfg.damp;
        let one_minus_alpha = 1.0 - alpha;

        for iter in 1..=cfg.bp_iters {
            iters_done = iter;
            // Serial (layered) schedule across check nodes.
            for (ci, eids) in model.check_edges.iter().enumerate() {
                let deg = eids.len();
                if deg == 0 {
                    continue;
                }
                let s_i = syndrome[ci] as usize;

                // Variable-to-check messages in probability domain after exact log subtraction.
                for (k, &eid) in eids.iter().enumerate() {
                    let e = &model.edges[eid];
                    let j = e.var;
                    let q_log = normalize_log3([
                        self.log_b[j][0] - self.log_r[eid][0],
                        self.log_b[j][1] - self.log_r[eid][1],
                        self.log_b[j][2] - self.log_r[eid][2],
                    ]);
                    let q_prob = log_to_prob3(q_log);
                    // Transform by coefficient c in {1, 2}: c=2 swaps indices 1 and 2.
                    self.u_msgs[k] = if e.coeff == 1 {
                        q_prob
                    } else {
                        [q_prob[0], q_prob[2], q_prob[1]]
                    };
                }

                // Exact forward-backward 3-point cyclic convolution.
                self.prefix[0] = [1.0, 0.0, 0.0];
                for k in 0..deg {
                    self.prefix[k + 1] = conv3(self.prefix[k], self.u_msgs[k]);
                }
                self.suffix[deg] = [1.0, 0.0, 0.0];
                for k in (0..deg).rev() {
                    self.suffix[k] = conv3(self.u_msgs[k], self.suffix[k + 1]);
                }

                // Update check-to-variable messages and variable beliefs immediately (serial).
                for (k, &eid) in eids.iter().enumerate() {
                    let e = &model.edges[eid];
                    let j = e.var;
                    let other = conv3(self.prefix[k], self.suffix[k + 1]);
                    // r(v) proportional to P(sum_other == (s_i - c*v) mod 3).
                    let r_prob = if e.coeff == 1 {
                        [
                            other[s_i],
                            other[(s_i + 2) % 3],
                            other[(s_i + 1) % 3],
                        ]
                    } else {
                        [
                            other[s_i],
                            other[(s_i + 1) % 3],
                            other[(s_i + 2) % 3],
                        ]
                    };
                    let r_exact = prob_to_log3(r_prob);
                    let r_old = self.log_r[eid];
                    let r_new = if one_minus_alpha > 0.0 {
                        normalize_log3([
                            alpha * r_exact[0] + one_minus_alpha * r_old[0],
                            alpha * r_exact[1] + one_minus_alpha * r_old[1],
                            alpha * r_exact[2] + one_minus_alpha * r_old[2],
                        ])
                    } else {
                        r_exact
                    };
                    self.log_b[j][0] += r_new[0] - r_old[0];
                    self.log_b[j][1] += r_new[1] - r_old[1];
                    self.log_b[j][2] += r_new[2] - r_old[2];
                    self.log_b[j] = normalize_log3(self.log_b[j]);
                    self.log_r[eid] = r_new;
                }
            }

            // Refresh log_b from scratch once per iteration to eliminate any floating drift.
            for j in 0..n {
                let mut b = self.log_priors[j];
                for &eid in &model.var_edges[j] {
                    b[0] += self.log_r[eid][0];
                    b[1] += self.log_r[eid][1];
                    b[2] += self.log_r[eid][2];
                }
                self.log_b[j] = normalize_log3(b);
                let bp = self.log_b[j];
                self.err[j] = if bp[1] > bp[0] && bp[1] >= bp[2] {
                    1
                } else if bp[2] > bp[0] && bp[2] > bp[1] {
                    2
                } else {
                    0
                };
            }

            if model.check_syndrome(&self.err, syndrome) {
                converged = true;
                break;
            }
        }

        if converged && !cfg.force_osd {
            return DecodeResult {
                error: self.err.clone(),
                converged: true,
                osd_used: false,
                iters: iters_done,
                syndrome_ok: true,
            };
        }

        // Run GF(3) Ordered Statistics Decoding with Combination Sweep (OSD-CS).
        for j in 0..n {
            let p = log_to_prob3(self.log_b[j]);
            self.p0_post[j] = p[0];
        }
        self.col_order.clear();
        self.col_order.extend(0..n);
        // Ascending p0_post == descending marginal error probability (1 - q0).
        self.col_order.sort_by(|&a, &b| {
            self.p0_post[a]
                .partial_cmp(&self.p0_post[b])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    self.p0_prior[a]
                        .partial_cmp(&self.p0_prior[b])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.cmp(&b))
        });
        for (pos, &orig) in self.col_order.iter().enumerate() {
            self.col_pos[orig] = pos;
        }

        // Build bit-sliced GF(3) matrix in ranked column order.
        let n_chunks = (n + 63) >> 6;
        let mut mat: Vec<Gf3Row> = Vec::with_capacity(m);
        for eids in &model.check_edges {
            let mut row = Gf3Row::zeros(n_chunks);
            for &eid in eids {
                let e = &model.edges[eid];
                let cp = self.col_pos[e.var];
                let cur = row.get(cp);
                row.set(cp, add3(cur, e.coeff));
            }
            mat.push(row);
        }
        self.syn_buf.copy_from_slice(syndrome);

        // Forward GF(3) Gaussian elimination to extract an information set (upper triangular U).
        let mut pivot_cols: Vec<usize> = Vec::with_capacity(m);
        let mut free_cols: Vec<usize> = Vec::with_capacity(cfg.osd_w);
        let mut rank = 0usize;
        for c_pos in 0..n {
            if rank == m {
                free_cols.push(c_pos);
                continue;
            }
            let w = c_pos >> 6;
            let bit = 1u64 << (c_pos & 63);
            let mut piv = None;
            for r in rank..m {
                if ((mat[r].b1[w] | mat[r].b2[w]) & bit) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let Some(p_row) = piv else {
                free_cols.push(c_pos);
                continue;
            };
            if p_row != rank {
                mat.swap(rank, p_row);
                self.syn_buf.swap(rank, p_row);
            }
            // Normalize pivot entry to 1 mod 3.
            let p_val = if (mat[rank].b1[w] & bit) != 0 { 1u8 } else { 2u8 };
            if p_val == 2 {
                mat[rank].scale2_in_place(w);
                self.syn_buf[rank] = mul3(2, self.syn_buf[rank]);
            }
            // Eliminate c_pos from all rows below `rank`.
            let (head, tail) = mat.split_at_mut(rank + 1);
            let piv_ref = &head[rank];
            let s_piv = self.syn_buf[rank];
            for (offset, row) in tail.iter_mut().enumerate() {
                let rv = if (row.b1[w] & bit) != 0 {
                    1u8
                } else if (row.b2[w] & bit) != 0 {
                    2u8
                } else {
                    0u8
                };
                if rv != 0 {
                    let factor = neg3(rv); // 0 = rv + factor*1 (mod 3)
                    row.add_mul_from(piv_ref, factor, w);
                    if s_piv != 0 {
                        let sr = &mut self.syn_buf[rank + 1 + offset];
                        *sr = add3(*sr, mul3(factor, s_piv));
                    }
                }
            }
            pivot_cols.push(c_pos);
            rank += 1;
        }

        // Check if syndrome lies in the column space of H (rows >= rank must have zero rhs).
        let syndrome_feasible = self.syn_buf[rank..m].iter().all(|&s| s == 0);

        // Extract compact upper-triangular pivot matrix for fast back-substitution.
        // Store sparse entries (k, u_{i, p_k}) for each row i with k > i.
        let mut u_piv_sparse: Vec<Vec<(usize, u8)>> = Vec::with_capacity(rank);
        for i in 0..rank {
            let mut entries = Vec::new();
            for (k, &pk) in pivot_cols.iter().enumerate().skip(i + 1) {
                let val = mat[i].get(pk);
                if val != 0 {
                    entries.push((k, val));
                }
            }
            u_piv_sparse.push(entries);
        }

        // Back-solve OSD-0: x0 solves U_piv * x0 = syn_buf[0..rank] (mod 3).
        let mut x0 = vec![0u8; rank];
        for i in (0..rank).rev() {
            let mut acc = self.syn_buf[i];
            for &(k, uik) in &u_piv_sparse[i] {
                let xk = x0[k];
                if xk != 0 {
                    acc = sub3(acc, mul3(uik, xk));
                }
            }
            x0[i] = acc;
        }

        // Precompute pivot NLL table and OSD-0 cost.
        let mut piv_nll: Vec<[f64; 3]> = Vec::with_capacity(rank);
        let mut best_cost = 0.0f64;
        for (i, &pk) in pivot_cols.iter().enumerate() {
            let orig = self.col_order[pk];
            let nd = self.nll_diff[orig];
            best_cost += nd[x0[i] as usize];
            piv_nll.push(nd);
        }

        let mut best_x = x0.clone();
        let mut best_flips: Vec<(usize, u8)> = Vec::new();

        // Combination sweep (order 1 and order 2) over top `w_eff` free columns.
        if cfg.osd_order >= 1 && cfg.osd_w > 0 && !free_cols.is_empty() {
            let w_eff = cfg.osd_w.min(free_cols.len());
            let mut deltas: Vec<Vec<u8>> = Vec::with_capacity(w_eff);
            let mut free_nll: Vec<[f64; 3]> = Vec::with_capacity(w_eff);
            for &fc in &free_cols[..w_eff] {
                let mut d = vec![0u8; rank];
                for i in (0..rank).rev() {
                    let mut acc = neg3(mat[i].get(fc));
                    for &(k, uik) in &u_piv_sparse[i] {
                        let dk = d[k];
                        if dk != 0 {
                            acc = sub3(acc, mul3(uik, dk));
                        }
                    }
                    d[i] = acc;
                }
                deltas.push(d);
                free_nll.push(self.nll_diff[self.col_order[fc]]);
            }

            // Order-1 sweep: single free column flip v in {1, 2}.
            for a in 0..w_eff {
                let da = &deltas[a];
                for v in 1u8..=2u8 {
                    let mut cost = free_nll[a][v as usize];
                    if cost >= best_cost {
                        continue;
                    }
                    for i in 0..rank {
                        let xi = add3(x0[i], mul3(da[i], v));
                        cost += piv_nll[i][xi as usize];
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        for i in 0..rank {
                            best_x[i] = add3(x0[i], mul3(da[i], v));
                        }
                        best_flips.clear();
                        best_flips.push((free_cols[a], v));
                    }
                }
            }

            // Order-2 sweep: pair of free column flips (va, vb) in {1, 2}^2.
            if cfg.osd_order >= 2 && w_eff >= 2 {
                for a in 0..w_eff {
                    let da = &deltas[a];
                    for b in (a + 1)..w_eff {
                        let db = &deltas[b];
                        for va in 1u8..=2u8 {
                            let ca = free_nll[a][va as usize];
                            if ca >= best_cost {
                                continue;
                            }
                            for vb in 1u8..=2u8 {
                                let mut cost = ca + free_nll[b][vb as usize];
                                if cost >= best_cost {
                                    continue;
                                }
                                let ma = MUL3[va as usize];
                                let mb = MUL3[vb as usize];
                                for i in 0..rank {
                                    let t = add3(x0[i], ma[da[i] as usize]);
                                    let xi = add3(t, mb[db[i] as usize]);
                                    cost += piv_nll[i][xi as usize];
                                }
                                if cost < best_cost {
                                    best_cost = cost;
                                    for i in 0..rank {
                                        let t = add3(x0[i], ma[da[i] as usize]);
                                        best_x[i] = add3(t, mb[db[i] as usize]);
                                    }
                                    best_flips.clear();
                                    best_flips.push((free_cols[a], va));
                                    best_flips.push((free_cols[b], vb));
                                }
                            }
                        }
                    }
                }
            }
        }

        // Map solution back to original fault indices.
        self.err.fill(0);
        for (i, &pk) in pivot_cols.iter().enumerate() {
            self.err[self.col_order[pk]] = best_x[i];
        }
        for (fc, v) in best_flips {
            self.err[self.col_order[fc]] = v;
        }

        let syndrome_ok = syndrome_feasible && model.check_syndrome(&self.err, syndrome);
        DecodeResult {
            error: self.err.clone(),
            converged,
            osd_used: true,
            iters: iters_done,
            syndrome_ok,
        }
    }
}

fn read_u8_file<P: AsRef<Path>>(path: P) -> Result<Vec<u8>, String> {
    let mut f = File::open(path.as_ref())
        .map_err(|e| format!("Failed to open {:?}: {}", path.as_ref(), e))?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)
        .map_err(|e| format!("Failed to read {:?}: {}", path.as_ref(), e))?;
    Ok(buf)
}

#[derive(Default)]
struct Args {
    tdem: Option<String>,
    syns: Option<String>,
    obs: Option<String>,
    erasures: Option<String>,
    out_pred: Option<String>,
    shots: Option<usize>,
    threads: Option<usize>,
    bp_iters: usize,
    damp: f64,
    osd_order: usize,
    osd_w: usize,
    force_osd: bool,
    json: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        bp_iters: 50,
        damp: 0.85,
        osd_order: 2,
        osd_w: 20,
        ..Args::default()
    };
    let raw: Vec<String> = env::args().skip(1).collect();
    let mut i = 0;
    if i < raw.len() && (raw[i] == "bench-tdem" || raw[i] == "decode") {
        i += 1;
    }
    while i < raw.len() {
        match raw[i].as_str() {
            "--tdem" => {
                i += 1;
                args.tdem = Some(raw.get(i).ok_or("Missing --tdem value")?.clone());
            }
            "--syns" => {
                i += 1;
                args.syns = Some(raw.get(i).ok_or("Missing --syns value")?.clone());
            }
            "--obs" => {
                i += 1;
                args.obs = Some(raw.get(i).ok_or("Missing --obs value")?.clone());
            }
            "--erasures" => {
                i += 1;
                args.erasures = Some(raw.get(i).ok_or("Missing --erasures value")?.clone());
            }
            "--out-pred" => {
                i += 1;
                args.out_pred = Some(raw.get(i).ok_or("Missing --out-pred value")?.clone());
            }
            "--shots" => {
                i += 1;
                args.shots = Some(
                    raw.get(i)
                        .ok_or("Missing --shots value")?
                        .parse()
                        .map_err(|_| "Invalid --shots")?,
                );
            }
            "--threads" => {
                i += 1;
                args.threads = Some(
                    raw.get(i)
                        .ok_or("Missing --threads value")?
                        .parse()
                        .map_err(|_| "Invalid --threads")?,
                );
            }
            "--bp-iters" => {
                i += 1;
                args.bp_iters = raw
                    .get(i)
                    .ok_or("Missing --bp-iters value")?
                    .parse()
                    .map_err(|_| "Invalid --bp-iters")?;
            }
            "--damp" => {
                i += 1;
                args.damp = raw
                    .get(i)
                    .ok_or("Missing --damp value")?
                    .parse()
                    .map_err(|_| "Invalid --damp")?;
            }
            "--osd-order" => {
                i += 1;
                args.osd_order = raw
                    .get(i)
                    .ok_or("Missing --osd-order value")?
                    .parse()
                    .map_err(|_| "Invalid --osd-order")?;
            }
            "--osd-w" => {
                i += 1;
                args.osd_w = raw
                    .get(i)
                    .ok_or("Missing --osd-w value")?
                    .parse()
                    .map_err(|_| "Invalid --osd-w")?;
            }
            "--force-osd" => {
                args.force_osd = true;
            }
            "--json" => {
                args.json = true;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: qutrit-decode --tdem <path> --syns <path> [--obs <path>] [--erasures <path>] \
                     [--shots N] [--threads T] [--bp-iters 50] [--damp 0.85] \
                     [--osd-order 0|1|2] [--osd-w 20] [--force-osd] [--out-pred <path>] [--json]"
                );
                std::process::exit(0);
            }
            other => {
                return Err(format!("Unknown argument: {}", other));
            }
        }
        i += 1;
    }
    Ok(args)
}

#[derive(Default)]
struct ChunkStats {
    converged: usize,
    osd_used: usize,
    iters_sum: usize,
    syn_mismatches: usize,
    logical_errors_any: usize,
    logical_obs_mismatches: usize,
    preds: Vec<u8>,
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    let tdem_path = args.tdem.ok_or("Missing required --tdem")?;
    let syns_path = args.syns.ok_or("Missing required --syns")?;

    let model = Arc::new(TdemModel::from_tdem_file(&tdem_path)?);
    let m = model.num_detectors;
    let n = model.num_faults;
    let k = model.num_observables;

    let syns = Arc::new(read_u8_file(&syns_path)?);
    if m == 0 {
        return Err("TDEM has 0 detectors".to_string());
    }
    if syns.len() % m != 0 {
        return Err(format!(
            "Syndromes byte length {} is not a multiple of num_detectors {}",
            syns.len(),
            m
        ));
    }
    let total_shots = syns.len() / m;
    let shots = args.shots.unwrap_or(total_shots).min(total_shots);
    if let Some(&bad) = syns[..shots * m].iter().find(|&&v| v > 2) {
        return Err(format!("Syndrome value {} out of GF(3) range {{0,1,2}}", bad));
    }

    let obs = if let Some(ref obs_path) = args.obs {
        let data = read_u8_file(obs_path)?;
        if data.len() < shots * k {
            return Err(format!(
                "Observables byte length {} < shots * K ({})",
                data.len(),
                shots * k
            ));
        }
        if let Some(&bad) = data[..shots * k].iter().find(|&&v| v > 2) {
            return Err(format!("Observable value {} out of GF(3) range {{0,1,2}}", bad));
        }
        Some(Arc::new(data))
    } else {
        None
    };

    let erasures = if let Some(ref er_path) = args.erasures {
        let data = read_u8_file(er_path)?;
        if data.len() < shots * n {
            return Err(format!(
                "Erasures byte length {} < shots * N ({})",
                data.len(),
                shots * n
            ));
        }
        Some(Arc::new(data))
    } else {
        None
    };

    let cfg = Arc::new(DecodeConfig {
        bp_iters: args.bp_iters,
        damp: args.damp,
        osd_order: args.osd_order,
        osd_w: args.osd_w,
        force_osd: args.force_osd,
    });

    let max_threads = thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(4);
    let num_threads = args.threads.unwrap_or(max_threads).max(1).min(shots.max(1));
    let write_preds = args.out_pred.is_some();

    let t0 = Instant::now();
    let chunk_size = (shots + num_threads - 1) / num_threads;
    let mut handles = Vec::with_capacity(num_threads);

    for tid in 0..num_threads {
        let start = tid * chunk_size;
        let end = (start + chunk_size).min(shots);
        if start >= end {
            continue;
        }
        let model_c = Arc::clone(&model);
        let syns_c = Arc::clone(&syns);
        let obs_c = obs.as_ref().map(Arc::clone);
        let er_c = erasures.as_ref().map(Arc::clone);
        let cfg_c = Arc::clone(&cfg);

        handles.push(thread::spawn(move || {
            let mut scratch = DecoderScratch::new(&model_c);
            let mut stats = ChunkStats::default();
            if write_preds {
                stats.preds.reserve((end - start) * k);
            }
            let mut pred_obs = vec![0u8; k];
            for s in start..end {
                let syn_slice = &syns_c[s * m..(s + 1) * m];
                let er_slice = er_c.as_ref().map(|e| &e[s * n..(s + 1) * n]);
                let res = scratch.decode_shot(&model_c, syn_slice, er_slice, &cfg_c);
                if res.converged {
                    stats.converged += 1;
                }
                if res.osd_used {
                    stats.osd_used += 1;
                }
                stats.iters_sum += res.iters;
                if !res.syndrome_ok {
                    stats.syn_mismatches += 1;
                }
                model_c.compute_observables(&res.error, &mut pred_obs);
                if write_preds {
                    stats.preds.extend_from_slice(&pred_obs);
                }
                if let Some(ref obs_data) = obs_c {
                    let true_obs = &obs_data[s * k..(s + 1) * k];
                    let mut any_err = false;
                    for l in 0..k {
                        if pred_obs[l] != true_obs[l] {
                            any_err = true;
                            stats.logical_obs_mismatches += 1;
                        }
                    }
                    if any_err {
                        stats.logical_errors_any += 1;
                    }
                }
            }
            stats
        }));
    }

    let mut total = ChunkStats::default();
    if write_preds {
        total.preds.reserve(shots * k);
    }
    for h in handles {
        let st = h.join().map_err(|_| "Worker thread panicked".to_string())?;
        total.converged += st.converged;
        total.osd_used += st.osd_used;
        total.iters_sum += st.iters_sum;
        total.syn_mismatches += st.syn_mismatches;
        total.logical_errors_any += st.logical_errors_any;
        total.logical_obs_mismatches += st.logical_obs_mismatches;
        if write_preds {
            total.preds.extend_from_slice(&st.preds);
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let us_per_shot = if shots > 0 {
        (elapsed_ms * 1000.0) / (shots as f64)
    } else {
        0.0
    };
    let conv_rate = if shots > 0 {
        (total.converged as f64) / (shots as f64)
    } else {
        1.0
    };
    let avg_bp_iters = if shots > 0 {
        (total.iters_sum as f64) / (shots as f64)
    } else {
        0.0
    };
    let ler_any = if shots > 0 && obs.is_some() {
        (total.logical_errors_any as f64) / (shots as f64)
    } else {
        0.0
    };
    let ler_per_obs = if shots > 0 && k > 0 && obs.is_some() {
        (total.logical_obs_mismatches as f64) / ((shots * k) as f64)
    } else {
        0.0
    };

    if let Some(ref out_path) = args.out_pred {
        let mut f = File::create(out_path)
            .map_err(|e| format!("Failed to create --out-pred {}: {}", out_path, e))?;
        f.write_all(&total.preds)
            .map_err(|e| format!("Failed to write --out-pred {}: {}", out_path, e))?;
    }

    if args.json {
        println!(
            "{{\"shots\":{},\"num_detectors\":{},\"num_faults\":{},\"num_observables\":{},\
             \"threads\":{},\"bp_iters_max\":{},\"damp\":{},\"osd_order\":{},\"osd_w\":{},\
             \"converged\":{},\"convergence_rate\":{:.8},\"osd_invoked\":{},\
             \"avg_bp_iters\":{:.6},\"syndrome_mismatches\":{},\
             \"logical_errors_any\":{},\"ler_any\":{:.10},\
             \"logical_obs_mismatches\":{},\"ler_per_obs\":{:.10},\
             \"elapsed_ms\":{:.4},\"us_per_shot\":{:.4}}}",
            shots,
            m,
            n,
            k,
            num_threads,
            cfg.bp_iters,
            cfg.damp,
            cfg.osd_order,
            cfg.osd_w,
            total.converged,
            conv_rate,
            total.osd_used,
            avg_bp_iters,
            total.syn_mismatches,
            total.logical_errors_any,
            ler_any,
            total.logical_obs_mismatches,
            ler_per_obs,
            elapsed_ms,
            us_per_shot
        );
    } else {
        println!(
            "qutrit-decode: shots={} M={} N={} K={} threads={} | conv={:.2}% osd={} avg_iters={:.2} \
             syn_err={} ler_any={:.6} ler_obs={:.6} | {:.2} ms ({:.2} us/shot)",
            shots,
            m,
            n,
            k,
            num_threads,
            conv_rate * 100.0,
            total.osd_used,
            avg_bp_iters,
            total.syn_mismatches,
            ler_any,
            ler_per_obs,
            elapsed_ms,
            us_per_shot
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compute_syn(model: &TdemModel, err: &[u8]) -> Vec<u8> {
        let mut s = vec![0u8; model.num_detectors];
        for (i, eids) in model.check_edges.iter().enumerate() {
            let mut acc = 0u8;
            for &eid in eids {
                let e = &model.edges[eid];
                if err[e.var] != 0 {
                    acc = add3(acc, mul3(e.coeff, err[e.var]));
                }
            }
            s[i] = acc;
        }
        s
    }

    /// Build a ternary Hamming-like [13, 10, 3]_3 code with mixed coeffs {1,2}.
    fn build_ternary_hamming() -> TdemModel {
        let p = 0.03f64;
        let priors = vec![[1.0 - p, p * 0.5, p * 0.5]; 13];
        // 3 checks, all 13 projective columns in PG(2, 3) normalized so first nonzero is 1.
        let mut cols: Vec<(u8, u8, u8)> = Vec::new();
        for a in 0u8..3 {
            for b in 0u8..3 {
                for c in 0u8..3 {
                    let first = if a != 0 {
                        a
                    } else if b != 0 {
                        b
                    } else if c != 0 {
                        c
                    } else {
                        continue;
                    };
                    if first == 1 {
                        cols.push((a, b, c));
                    }
                }
            }
        }
        assert_eq!(cols.len(), 13);
        let mut ce = Vec::new();
        let mut oe = Vec::new();
        for (j, &(a, b, c)) in cols.iter().enumerate() {
            let mut ent = Vec::new();
            if a != 0 {
                ent.push((0, a));
            }
            if b != 0 {
                ent.push((1, b));
            }
            if c != 0 {
                ent.push((2, c));
            }
            ce.push(ent);
            oe.push(vec![(0, ((j % 2) + 1) as u8)]);
        }
        TdemModel::from_components(3, 13, 1, priors, ce, oe).unwrap()
    }

    /// Build a ternary [[7,1,3]]_3-like CSS Z-check LDPC test matrix with weight-3/4 checks and mixed {1,2} weights.
    fn build_ternary_rep_grid(l: usize, p: f64) -> TdemModel {
        // 2D ternary toric-like X-check matrix on LxL grid (2*L^2 edges, L^2 checks).
        // Each plaquette (r,c) connects top(+1), bottom(+2), left(+1), right(+2) mod 3.
        let n = 2 * l * l;
        let m = l * l;
        let priors = vec![[1.0 - p, p * 0.5, p * 0.5]; n];
        let mut ce = vec![Vec::new(); n];
        let mut oe = vec![Vec::new(); n];
        for r in 0..l {
            for c in 0..l {
                let p_idx = r * l + c;
                let h_top = r * l + c;
                let h_bot = ((r + 1) % l) * l + c;
                let v_left = l * l + r * l + c;
                let v_right = l * l + r * l + ((c + 1) % l);
                ce[h_top].push((p_idx, 1));
                ce[h_bot].push((p_idx, 2));
                ce[v_left].push((p_idx, 1));
                ce[v_right].push((p_idx, 2));
            }
        }
        // Logical observable: horizontal row r=0 of vertical edges (coeff 1).
        for c in 0..l {
            oe[l * l + c].push((0, 1));
        }
        TdemModel::from_components(m, n, 1, priors, ce, oe).unwrap()
    }

    #[test]
    fn test_conv3_exactness() {
        let a = [0.6, 0.25, 0.15];
        let b = [0.3, 0.5, 0.2];
        let c = conv3(a, b);
        let sum: f64 = c.iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        // Check identity element.
        let id = [1.0, 0.0, 0.0];
        let cid = conv3(a, id);
        for i in 0..3 {
            assert!((cid[i] - a[i]).abs() < 1e-12);
        }
        // Check commutativity.
        let cab = conv3(a, b);
        let cba = conv3(b, a);
        for i in 0..3 {
            assert!((cab[i] - cba[i]).abs() < 1e-12);
        }
        // Check exact manual values: c0 = 0.6*0.3 + 0.25*0.2 + 0.15*0.5 = 0.18 + 0.05 + 0.075 = 0.305
        assert!((c[0] - 0.305).abs() < 1e-12);
        assert!((c[1] - 0.405).abs() < 1e-12);
        assert!((c[2] - 0.290).abs() < 1e-12);
    }

    #[test]
    fn test_hamming_all_single_trit_errors() {
        let model = build_ternary_hamming();
        let cfg = DecodeConfig::default();
        let mut scratch = DecoderScratch::new(&model);
        // All 26 non-zero single-trit errors (13 positions x {1, 2}) must recover EXACTLY.
        for j in 0..13 {
            for val in 1u8..=2u8 {
                let mut err = vec![0u8; 13];
                err[j] = val;
                let syn = compute_syn(&model, &err);
                let res = scratch.decode_shot(&model, &syn, None, &cfg);
                assert!(res.syndrome_ok, "syndrome mismatch for j={} v={}", j, val);
                assert_eq!(res.error, err, "exact recovery failed for j={} v={}", j, val);
            }
        }
    }

    #[test]
    fn test_toric_gf3_single_double_triple_recovery() {
        let l = 6; // distance 6 over GF(3) -> corrects up to 2 errors always, most 3-trit errors
        let model = build_ternary_rep_grid(l, 0.02);
        let cfg = DecodeConfig {
            bp_iters: 50,
            damp: 0.85,
            osd_order: 2,
            osd_w: 20,
            force_osd: false,
        };
        let mut scratch = DecoderScratch::new(&model);
        let mut true_obs = vec![0u8; 1];
        let mut pred_obs = vec![0u8; 1];

        // Single-trit errors across all positions and both values {1,2}.
        for j in 0..model.num_faults {
            for v in 1u8..=2u8 {
                let mut err = vec![0u8; model.num_faults];
                err[j] = v;
                let syn = compute_syn(&model, &err);
                let res = scratch.decode_shot(&model, &syn, None, &cfg);
                assert!(res.syndrome_ok);
                model.compute_observables(&err, &mut true_obs);
                model.compute_observables(&res.error, &mut pred_obs);
                assert_eq!(pred_obs, true_obs, "logical failure on single error j={} v={}", j, v);
            }
        }

        // Double-trit errors (diverse pairs across {1,2} x {1,2}).
        let pairs = [(0, 1), (0, 7), (5, 19), (12, 40), (36, 42), (37, 71), (10, 50)];
        for &(a, b) in &pairs {
            for va in 1u8..=2u8 {
                for vb in 1u8..=2u8 {
                    let mut err = vec![0u8; model.num_faults];
                    err[a] = va;
                    err[b] = vb;
                    let syn = compute_syn(&model, &err);
                    let res = scratch.decode_shot(&model, &syn, None, &cfg);
                    assert!(res.syndrome_ok, "syndrome failed double ({},{})", a, b);
                    model.compute_observables(&err, &mut true_obs);
                    model.compute_observables(&res.error, &mut pred_obs);
                    assert_eq!(pred_obs, true_obs, "logical fail double ({},{}) ({},{})", a, b, va, vb);
                }
            }
        }

        // Triple-trit well-separated errors on L=8 code (distance 8 > 6).
        let model8 = build_ternary_rep_grid(8, 0.02);
        let mut scratch8 = DecoderScratch::new(&model8);
        let triples = [(0, 19, 85), (4, 38, 110), (10, 60, 120)];
        for &(a, b, c) in &triples {
            for &(va, vb, vc) in &[(1u8, 2u8, 1u8), (2u8, 1u8, 2u8)] {
                let mut err = vec![0u8; model8.num_faults];
                err[a] = va;
                err[b] = vb;
                err[c] = vc;
                let syn = compute_syn(&model8, &err);
                let res = scratch8.decode_shot(&model8, &syn, None, &cfg);
                assert!(res.syndrome_ok, "syndrome failed triple ({},{},{})", a, b, c);
                model8.compute_observables(&err, &mut true_obs);
                model8.compute_observables(&res.error, &mut pred_obs);
                assert_eq!(
                    pred_obs, true_obs,
                    "logical fail triple ({},{},{}) ({},{},{})",
                    a, b, c, va, vb, vc
                );
            }
        }
    }

    #[test]
    fn test_osd_cs_forced_exact_syndrome_and_asymmetric_priors() {
        // Test asymmetric priors (p1 != p2) and forced OSD-CS order 2.
        let n = 8;
        let m = 4;
        let priors = vec![
            [0.80, 0.18, 0.02], // strongly prefers 1 over 2
            [0.80, 0.02, 0.18], // strongly prefers 2 over 1
            [0.95, 0.025, 0.025],
            [0.95, 0.025, 0.025],
            [0.95, 0.025, 0.025],
            [0.95, 0.025, 0.025],
            [0.95, 0.025, 0.025],
            [0.95, 0.025, 0.025],
        ];
        // Check 0: e0 + e1 == s0; check 1: e1 + 2*e2 == s1; check 2: 2*e2 + e3 + e4 == s2; check 3: e5 + e6 + 2*e7 + e0 == s3
        let ce = vec![
            vec![(0, 1), (3, 1)],
            vec![(0, 1), (1, 1)],
            vec![(1, 2), (2, 2)],
            vec![(2, 1)],
            vec![(2, 1)],
            vec![(3, 1)],
            vec![(3, 1)],
            vec![(3, 2)],
        ];
        let oe = vec![vec![(0, 1)]; n];
        let model = TdemModel::from_components(m, n, 1, priors, ce, oe).unwrap();
        let cfg = DecodeConfig {
            bp_iters: 20,
            damp: 0.85,
            osd_order: 2,
            osd_w: 8,
            force_osd: true,
        };
        let mut scratch = DecoderScratch::new(&model);
        // Error on fault 0 = 1 (favored), fault 1 = 2 (favored).
        let err = vec![1, 2, 0, 0, 0, 0, 0, 0];
        let syn = compute_syn(&model, &err);
        let res = scratch.decode_shot(&model, &syn, None, &cfg);
        assert!(res.osd_used);
        assert!(res.syndrome_ok);
        assert_eq!(res.error, err);
    }

    #[test]
    fn test_erasure_prior_override() {
        let model = build_ternary_rep_grid(4, 0.005);
        let cfg = DecodeConfig {
            bp_iters: 30,
            damp: 0.85,
            osd_order: 2,
            osd_w: 16,
            force_osd: true,
        };
        let mut scratch = DecoderScratch::new(&model);
        // Place a weight-3 error at erased positions (which would exceed t=1 without erasure info).
        let mut err = vec![0u8; model.num_faults];
        let mut er = vec![0u8; model.num_faults];
        for &(idx, v) in &[(0, 1u8), (1, 2u8), (5, 2u8)] {
            err[idx] = v;
            er[idx] = 1;
        }
        let syn = compute_syn(&model, &err);
        let res = scratch.decode_shot(&model, &syn, Some(&er), &cfg);
        assert!(res.syndrome_ok);
        let mut true_obs = vec![0u8; 1];
        let mut pred_obs = vec![0u8; 1];
        model.compute_observables(&err, &mut true_obs);
        model.compute_observables(&res.error, &mut pred_obs);
        assert_eq!(pred_obs, true_obs);
    }

    #[test]
    fn test_tdem_parser_roundtrip() {
        let tmp = std::env::temp_dir().join("qutrit_decode_unit_test.tdem");
        let content = "\
# sample TDEM
TDEM 1
num_detectors 2
num_faults 3
num_observables 1
fault 0.90 0.05 0.05 D0:1 L0:1
fault 0.90 0.05 0.05 D0:2 D1:1
fault 0.90 0.05 0.05 D1:2 L0:2
";
        std::fs::write(&tmp, content).unwrap();
        let model = TdemModel::from_tdem_file(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(model.num_detectors, 2);
        assert_eq!(model.num_faults, 3);
        assert_eq!(model.num_observables, 1);
        assert_eq!(model.edges.len(), 4);
        let cfg = DecodeConfig::default();
        let mut scratch = DecoderScratch::new(&model);
        let err = vec![0, 2, 0];
        let syn = compute_syn(&model, &err);
        let res = scratch.decode_shot(&model, &syn, None, &cfg);
        assert!(res.syndrome_ok);
        assert_eq!(res.error, err);
    }

    #[test]
    fn test_coupled_noncss_depolarizing_4cycle_recovery() {
        // Coupled X, Z, and Y-like (XZ, XZ^2) fault lines creating 4-cycles over GF(3).
        // 4 checks (2 X-checks + 2 Z-checks) on 6 qutrits => 24 ternary fault lines (X, Z, XZ, XZ^2).
        let p = 0.01f64;
        let p_line = p / 4.0;
        let p0 = 1.0 - p_line;
        let mut ce = Vec::new();
        let mut oe = Vec::new();
        // Build simple commuting-like parity structure on 6 vars for X and Z sectors.
        // X-checks (0,1) detect Z errors; Z-checks (2,3) detect X errors.
        let hz: Vec<Vec<(usize, u8)>> = vec![
            vec![(0, 1)],
            vec![(0, 1), (1, 2)],
            vec![(1, 1)],
            vec![(0, 2)],
            vec![(0, 1), (1, 1)],
            vec![(1, 2)],
        ];
        let hx: Vec<Vec<(usize, u8)>> = vec![
            vec![(2, 1)],
            vec![(2, 2), (3, 1)],
            vec![(3, 1)],
            vec![(2, 1)],
            vec![(2, 1), (3, 2)],
            vec![(3, 2)],
        ];
        for q in 0..6 {
            // X line
            ce.push(hx[q].clone());
            oe.push(vec![(0, ((q % 2) + 1) as u8)]);
            // Z line
            ce.push(hz[q].clone());
            oe.push(vec![(1, ((q % 2) + 1) as u8)]);
            // XZ line
            let mut xz = hx[q].clone();
            xz.extend_from_slice(&hz[q]);
            ce.push(xz);
            oe.push(vec![(0, ((q % 2) + 1) as u8), (1, ((q % 2) + 1) as u8)]);
            // XZ^2 line
            let mut xz2 = hx[q].clone();
            for &(d, c) in &hz[q] {
                xz2.push((d, mul3(c, 2)));
            }
            ce.push(xz2);
            oe.push(vec![
                (0, ((q % 2) + 1) as u8),
                (1, mul3(((q % 2) + 1) as u8, 2)),
            ]);
        }
        let priors = vec![[p0, p_line * 0.5, p_line * 0.5]; 24];
        let model = TdemModel::from_components(4, 24, 2, priors, ce, oe).unwrap();
        let cfg = DecodeConfig::default();
        let mut scratch = DecoderScratch::new(&model);
        // Single XZ^2 fault on qutrit 1 (index 4*1 + 3 = 7) with value 2.
        let mut err = vec![0u8; 24];
        err[7] = 2;
        let syn = compute_syn(&model, &err);
        let res = scratch.decode_shot(&model, &syn, None, &cfg);
        assert!(res.syndrome_ok);
        // Must explain the exact syndrome with weight-1 solution (not split into weight-2 X+Z).
        let weight: usize = res.error.iter().filter(|&&v| v != 0).count();
        assert_eq!(weight, 1, "expected weight-1 correlated fault, got {:?}", res.error);
    }

    #[test]
    fn test_all_zero_syndrome_shortcut() {
        let model = build_ternary_rep_grid(4, 0.02);
        let cfg = DecodeConfig::default();
        let mut scratch = DecoderScratch::new(&model);
        let syn = vec![0u8; model.num_detectors];
        let res = scratch.decode_shot(&model, &syn, None, &cfg);
        assert!(res.converged);
        assert!(!res.osd_used);
        assert!(res.syndrome_ok);
        assert_eq!(res.iters, 0);
        assert!(res.error.iter().all(|&v| v == 0));
    }
}
