use std::f64::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct C64 {
    pub re: f64,
    pub im: f64,
}

impl C64 {
    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }

    #[inline]
    pub fn arg(self) -> f64 {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }

    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }

    #[inline]
    pub fn div(self, rhs: Self) -> Self {
        let denom = rhs.re * rhs.re + rhs.im * rhs.im;
        if denom == 0.0 || !denom.is_finite() {
            return Self::new(f64::INFINITY, 0.0);
        }
        Self::new(
            (self.re * rhs.re + self.im * rhs.im) / denom,
            (self.im * rhs.re - self.re * rhs.im) / denom,
        )
    }

    #[inline]
    pub fn exp(self) -> Self {
        let r = self.re.exp();
        Self::new(r * self.im.cos(), r * self.im.sin())
    }

    #[inline]
    pub fn ln(self) -> Self {
        Self::new(self.abs().ln(), self.arg())
    }

    #[inline]
    pub fn pow(self, p: Self) -> Self {
        if self.re == 0.0 && self.im == 0.0 {
            return Self::new(0.0, 0.0);
        }
        self.ln().mul(p).exp()
    }

    #[inline]
    pub fn sin(self) -> Self {
        Self::new(
            self.re.sin() * self.im.cosh(),
            self.re.cos() * self.im.sinh(),
        )
    }
}

/// Lanczos coefficients for g = 7, n = 9 (accurate to ~15 decimal digits).
const LANCZOS_G: f64 = 7.0;
const LANCZOS_P: [f64; 9] = [
    0.999_999_999_999_809_9,
    676.520_368_121_885_1,
    -1_259.139_216_722_402_8,
    771.323_428_777_653_1,
    -176.615_029_162_140_6,
    12.507_343_278_686_905,
    -0.138_571_095_265_720_12,
    9.984_369_578_019_572e-6,
    1.505_632_735_149_311_6e-7,
];

/// Evaluates the complex Gamma function Γ(z) using the Lanczos approximation
/// and Euler's reflection formula Γ(z) = π / (sin(πz) Γ(1 − z)) for Re(z) < 0.5.
pub fn gamma(z: C64) -> C64 {
    if z.re < 0.5 {
        let sin_pi_z = C64::new(PI * z.re, PI * z.im).sin();
        if sin_pi_z.abs() < 1e-12 {
            return C64::new(f64::INFINITY, 0.0);
        }
        let one_minus_z = C64::new(1.0 - z.re, -z.im);
        let denom = sin_pi_z.mul(gamma(one_minus_z));
        return C64::new(PI, 0.0).div(denom);
    }

    let zm1 = C64::new(z.re - 1.0, z.im);
    let mut x = C64::new(LANCZOS_P[0], 0.0);
    for (i, &p) in LANCZOS_P.iter().enumerate().skip(1) {
        let denom = C64::new(zm1.re + i as f64, zm1.im);
        x = x.add(C64::new(p, 0.0).div(denom));
    }

    let t = C64::new(zm1.re + LANCZOS_G + 0.5, zm1.im);
    let sqrt_2pi = (2.0 * PI).sqrt();
    let pow_term = t.pow(C64::new(zm1.re + 0.5, zm1.im));
    let exp_term = C64::new(-t.re, -t.im).exp();

    C64::new(sqrt_2pi, 0.0).mul(pow_term).mul(exp_term).mul(x)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Palette {
    MathariumWarm,
    SpectralPhase,
    OceanicCyclic,
}

impl Palette {
    pub fn name(self) -> &'static str {
        match self {
            Palette::MathariumWarm => "Warm Spectral (Matharium)",
            Palette::SpectralPhase => "Classic HSV Phase",
            Palette::OceanicCyclic => "Cyclic Twilight",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeightMode {
    SmoothShoulder,
    LinearClamped,
    SoftLog,
}

impl HeightMode {
    pub fn name(self) -> &'static str {
        match self {
            HeightMode::SmoothShoulder => "Exact + Smooth Poles",
            HeightMode::LinearClamped => "Hard Clamped",
            HeightMode::SoftLog => "Soft Log",
        }
    }
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> [f32; 3] {
    let h = h.rem_euclid(1.0) * 6.0;
    let i = h.floor() as i32;
    let f = h - i as f32;
    let p = v * (1.0 - s);
    let q = v * (1.0 - f * s);
    let t = v * (1.0 - (1.0 - f) * s);
    match i.rem_euclid(6) {
        0 => [v, t, p],
        1 => [q, v, p],
        2 => [p, v, t],
        3 => [p, q, v],
        4 => [t, p, v],
        _ => [v, p, q],
    }
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Maps argument θ ∈ [-π, π] to an RGB triple in [0, 1]^3.
pub fn phase_color(arg: f64, palette: Palette) -> [f32; 3] {
    let t = ((arg + PI) / (2.0 * PI)).rem_euclid(1.0) as f32;
    match palette {
        Palette::MathariumWarm => {
            // Cyclic warm-spectral palette matching Matharium's render:
            // arg=0 (t=0.5) -> warm cream-gold, +π/2 -> coral/orange, ±π -> crimson/teal, -π/2 -> sage/teal
            const STOPS: [[f32; 3]; 8] = [
                [0.24, 0.56, 0.62], // -π : deep teal
                [0.42, 0.72, 0.66], // -3π/4: seafoam
                [0.68, 0.80, 0.58], // -π/2: soft sage-lime
                [0.92, 0.78, 0.45], // -π/4: warm amber
                [0.95, 0.88, 0.68], //  0  : cream gold (positive real axis)
                [0.91, 0.53, 0.34], // +π/4: coral orange
                [0.78, 0.28, 0.28], // +π/2: terracotta red
                [0.46, 0.34, 0.56], // +3π/4: muted plum
            ];
            let scaled = t * STOPS.len() as f32;
            let idx = (scaled.floor() as usize) % STOPS.len();
            let next = (idx + 1) % STOPS.len();
            let frac = scaled - scaled.floor();
            // Smoothstep for silky phase gradients
            let s = frac * frac * (3.0 - 2.0 * frac);
            lerp_rgb(STOPS[idx], STOPS[next], s)
        }
        Palette::SpectralPhase => {
            let h = (t + 0.5).rem_euclid(1.0);
            hsv_to_rgb(h, 0.74, 0.94)
        }
        Palette::OceanicCyclic => {
            let a = t * std::f32::consts::TAU;
            let r = 0.55 + 0.40 * (a + 0.2).cos();
            let g = 0.45 + 0.36 * (a + 2.3).cos();
            let b = 0.65 + 0.33 * (a - 1.1).cos();
            [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
        }
    }
}

/// Maps modulus |Γ(z)| to a display height y in [0, max_height].
/// In `SmoothShoulder` mode, values up to `0.78 * max_height` are exact `|Γ(z)|`,
/// and poles taper smoothly up to `max_height` without harsh flat truncation.
pub fn map_height(mag: f64, max_height: f32, mode: HeightMode) -> f32 {
    if !mag.is_finite() || mag < 0.0 {
        return max_height;
    }
    let m = mag as f32;
    match mode {
        HeightMode::SmoothShoulder => {
            let knee = max_height * 0.72;
            if m <= knee {
                m
            } else {
                let headroom = (max_height - knee).max(0.05);
                knee + headroom * ((m - knee) / headroom).tanh()
            }
        }
        HeightMode::LinearClamped => m.min(max_height),
        HeightMode::SoftLog => {
            let scale = max_height / (1.0 + max_height).ln();
            (((1.0 + mag).ln() as f32) * scale).min(max_height)
        }
    }
}
