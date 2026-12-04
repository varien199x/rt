use crate::engine::SamplingParams;

/// Minimal deterministic xoshiro256** PRNG so sampling is 100% reproducible across runs.
#[derive(Debug, Clone)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(mut seed: u64) -> Self {
        let mut s = [0u64; 4];
        for slot in &mut s {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            *slot = z ^ (z >> 31);
        }
        Self { s }
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

pub fn argmax_token(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as u32
}

pub fn sample_token(logits: &[f32], params: &SamplingParams, rng: &mut Rng) -> u32 {
    if params.temperature <= 0.0 || params.top_k == 1 {
        return argmax_token(logits);
    }

    let k = if params.top_k == 0 || params.top_k > logits.len() {
        logits.len()
    } else {
        params.top_k
    };

    // Keep top-k candidates without sorting the entire 248K vocabulary
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i as u32, v));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                min_val = top[k - 1].1;
            }
        } else if v > min_val {
            top.pop();
            let pos = top.partition_point(|x| x.1 > v);
            top.insert(pos, (i as u32, v));
            min_val = top[k - 1].1;
        }
    }
    if top.len() < k {
        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
    }

    let max_logit = top[0].1;
    let inv_t = 1.0 / params.temperature;
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(top.len());
    let mut sum = 0.0f32;
    for (id, logit) in top {
        let p = ((logit - max_logit) * inv_t).exp();
        sum += p;
        probs.push((id, p));
    }

    // Apply top-p nucleus cutoff
    let mut cum = 0.0f32;
    let mut cutoff = probs.len();
    for (i, (_, p)) in probs.iter().enumerate() {
        cum += *p / sum;
        if cum >= params.top_p {
            cutoff = i + 1;
            break;
        }
    }
    probs.truncate(cutoff.max(1));

    let norm: f32 = probs.iter().map(|(_, p)| *p).sum();
    let mut target = rng.next_f32() * norm;
    for &(id, p) in &probs {
        target -= p;
        if target <= 0.0 {
            return id;
        }
    }
    probs[0].0
}

#[derive(Debug, Clone)]
pub struct FidelityMetrics {
    pub max_abs_diff: f32,
    pub mean_abs_diff: f32,
    pub rmse: f32,
    pub kl_div_ref_to_cand: f64,
    pub top1_match: bool,
    pub top5_overlap: usize,
    pub top10_overlap: usize,
    pub ref_top1: u32,
    pub cand_top1: u32,
}

/// Computes numerical fidelity metrics between reference logits `ref_l` and candidate logits `cand_l`.
pub fn compare_logits(ref_l: &[f32], cand_l: &[f32]) -> FidelityMetrics {
    assert_eq!(ref_l.len(), cand_l.len());
    let n = ref_l.len();
    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;

    let mut ref_max = f32::NEG_INFINITY;
    let mut cand_max = f32::NEG_INFINITY;
    for i in 0..n {
        let d = (ref_l[i] - cand_l[i]).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_abs += d as f64;
        sum_sq += (d as f64) * (d as f64);
        if ref_l[i] > ref_max {
            ref_max = ref_l[i];
        }
        if cand_l[i] > cand_max {
            cand_max = cand_l[i];
        }
    }

    let mut ref_z = 0.0f64;
    let mut cand_z = 0.0f64;
    for i in 0..n {
        ref_z += ((ref_l[i] - ref_max) as f64).exp();
        cand_z += ((cand_l[i] - cand_max) as f64).exp();
    }
    let log_ref_z = ref_z.ln();
    let log_cand_z = cand_z.ln();
    let mut kl = 0.0f64;
    for i in 0..n {
        let lp = (ref_l[i] - ref_max) as f64 - log_ref_z;
        let lq = (cand_l[i] - cand_max) as f64 - log_cand_z;
        let p = lp.exp();
        if p > 1e-12 {
            kl += p * (lp - lq);
        }
    }

    let topk = |v: &[f32], k: usize| -> Vec<u32> {
        let mut idx: Vec<u32> = (0..v.len() as u32).collect();
        idx.select_nth_unstable_by(k.min(v.len() - 1), |&a, &b| {
            v[b as usize].total_cmp(&v[a as usize])
        });
        idx.truncate(k);
        idx.sort_unstable_by(|&a, &b| v[b as usize].total_cmp(&v[a as usize]));
        idx
    };
    let r10 = topk(ref_l, 10);
    let c10 = topk(cand_l, 10);
    let top5_overlap = r10[..5.min(r10.len())]
        .iter()
        .filter(|x| c10[..5.min(c10.len())].contains(x))
        .count();
    let top10_overlap = r10.iter().filter(|x| c10.contains(x)).count();

    FidelityMetrics {
        max_abs_diff: max_abs,
        mean_abs_diff: (sum_abs / n as f64) as f32,
        rmse: (sum_sq / n as f64).sqrt() as f32,
        kl_div_ref_to_cand: kl,
        top1_match: r10[0] == c10[0],
        top5_overlap,
        top10_overlap,
        ref_top1: r10[0],
        cand_top1: c10[0],
    }
}
