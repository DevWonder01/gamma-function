use macroquad::models::{Mesh, Vertex};
use macroquad::prelude::*;

use crate::complex_gamma::{gamma, map_height, phase_color, C64, HeightMode, Palette};

#[derive(Clone)]
pub struct SurfaceConfig {
    pub re_min: f32,
    pub re_max: f32,
    pub im_min: f32,
    pub im_max: f32,
    pub max_height: f32,
    pub height_scale: f32,
    pub resolution: usize,
    pub palette: Palette,
    pub height_mode: HeightMode,
    pub show_surface_grid: bool,
    pub show_contours: bool,
    pub alpha: f32,
}

pub struct Sample {
    pub arg: f64,
    pub y: f32,
    pub pos: Vec3,
    pub capped: bool,
}

pub struct GammaSurface {
    pub chunks: Vec<Mesh>,
    pub nx: usize,
    pub ny: usize,
    pub samples: Vec<Sample>,
}

/// Converts mathematical coordinates (Re(z), |Γ(z)|, Im(z)) into world space.
#[inline]
pub fn math_to_world(re: f32, height: f32, im: f32, height_scale: f32) -> Vec3 {
    vec3(re, height * height_scale, -im)
}

/// Warps grid spacing near integer poles on the real axis slightly? No—we keep uniform
/// math lines for crisp draped coordinates while using high resolution + chunking so
/// every quad renders cleanly without hitting macroquad's 5,000-index drawcall cap!
pub fn build_gamma_surface(cfg: &SurfaceConfig) -> GammaSurface {
    let nx = cfg.resolution.max(24);
    let ny = ((cfg.resolution as f32)
        * ((cfg.im_max - cfg.im_min) / (cfg.re_max - cfg.re_min)).clamp(0.45, 2.0))
        .round()
        .max(24.0) as usize;

    let stride = nx + 1;
    let mut samples = Vec::with_capacity((nx + 1) * (ny + 1));

    for j in 0..=ny {
        let v = j as f32 / ny as f32;
        let im = cfg.im_min + v * (cfg.im_max - cfg.im_min);
        for i in 0..=nx {
            let u = i as f32 / nx as f32;
            let re = cfg.re_min + u * (cfg.re_max - cfg.re_min);

            let g = gamma(C64::new(re as f64, im as f64));
            let mag = g.abs();
            let arg = if g.re.is_finite() && g.im.is_finite() {
                g.arg()
            } else {
                0.0
            };
            let raw_y = map_height(mag, cfg.max_height, cfg.height_mode);
            let capped = !mag.is_finite() || raw_y >= cfg.max_height - 1e-3;
            let pos = math_to_world(re, raw_y, im, cfg.height_scale);

            samples.push(Sample {
                arg,
                y: raw_y,
                pos,
                capped,
            });
        }
    }

    let light_main = vec3(0.48, 0.80, 0.36).normalize();
    let light_fill = vec3(-0.60, 0.42, -0.68).normalize();
    let alpha_u8 = (cfg.alpha.clamp(0.1, 1.0) * 255.0).round() as u8;

    let mut all_vertices = Vec::with_capacity(samples.len());
    for j in 0..=ny {
        for i in 0..=nx {
            let idx = j * stride + i;
            let s = &samples[idx];

            let i_prev = i.saturating_sub(1);
            let i_next = (i + 1).min(nx);
            let j_prev = j.saturating_sub(1);
            let j_next = (j + 1).min(ny);

            let dx = samples[j * stride + i_next].pos - samples[j * stride + i_prev].pos;
            let dz = samples[j_next * stride + i].pos - samples[j_prev * stride + i].pos;
            let mut n = dz.cross(dx);
            if n.length_squared() < 1e-10 {
                n = vec3(0.0, 1.0, 0.0);
            } else {
                n = n.normalize();
                if n.y < 0.0 {
                    n = -n;
                }
            }

            let mut rgb = phase_color(s.arg, cfg.palette);

            let mut shade_mul = 1.0f32;
            if cfg.show_contours && !s.capped {
                let h_frac = (s.y * 2.0).rem_euclid(1.0);
                let h_dist = h_frac.min(1.0 - h_frac);
                if h_dist < 0.035 {
                    shade_mul *= 0.86 + 0.14 * (h_dist / 0.035);
                }
            }

            // Soft satin matte-specular lighting
            let diff1 = n.dot(light_main).max(0.0);
            let diff2 = n.dot(light_fill).max(0.0);
            let half_v = (light_main + vec3(0.15, 0.72, 0.68).normalize()).normalize();
            let spec = n.dot(half_v).max(0.0).powf(20.0) * 0.12;

            // Gentle ambient occlusion on steep pole flanks + soft height lift
            let h_norm = (s.y / cfg.max_height.max(0.1)).clamp(0.0, 1.0);
            let shade = (0.48 + 0.44 * diff1 + 0.14 * diff2) * (0.90 + 0.16 * h_norm) * shade_mul;

            rgb[0] = (rgb[0] * shade + spec).clamp(0.0, 1.0);
            rgb[1] = (rgb[1] * shade + spec).clamp(0.0, 1.0);
            rgb[2] = (rgb[2] * shade + spec).clamp(0.0, 1.0);

            all_vertices.push(Vertex {
                position: s.pos,
                uv: vec2(i as f32 / nx as f32, j as f32 / ny as f32),
                color: [
                    (rgb[0] * 255.0) as u8,
                    (rgb[1] * 255.0) as u8,
                    (rgb[2] * 255.0) as u8,
                    alpha_u8,
                ],
                normal: vec4(n.x, n.y, n.z, 1.0),
            });
        }
    }

    // IMPORTANT: macroquad's default drawcall buffer clamps at 5,000 indices / 10,000 vertices!
    // Split into row-strip Mesh chunks so every single quad fits well under those limits.
    let max_rows_per_chunk = (3_600 / (nx * 6)).max(1);
    let mut chunks = Vec::new();

    let mut j_start = 0;
    while j_start < ny {
        let j_end = (j_start + max_rows_per_chunk).min(ny);
        let row_count = j_end - j_start;

        let vert_start = j_start * stride;
        let vert_end = (j_end + 1) * stride;
        let chunk_verts = all_vertices[vert_start..vert_end].to_vec();
        let mut chunk_indices = Vec::with_capacity(row_count * nx * 6);

        for local_j in 0..row_count {
            let global_j = j_start + local_j;
            for i in 0..nx {
                let a = (local_j * stride + i) as u16;
                let b = (local_j * stride + i + 1) as u16;
                let c = ((local_j + 1) * stride + i) as u16;
                let d = ((local_j + 1) * stride + i + 1) as u16;

                let ga = global_j * stride + i;
                let gb = ga + 1;
                let gc = (global_j + 1) * stride + i;
                let gd = gc + 1;

                // Keep SmoothShoulder poles completely closed, only skip flat hard-clamped tops
                if cfg.height_mode == HeightMode::LinearClamped
                    && samples[ga].capped
                    && samples[gb].capped
                    && samples[gc].capped
                    && samples[gd].capped
                {
                    continue;
                }

                chunk_indices.push(a);
                chunk_indices.push(b);
                chunk_indices.push(c);

                chunk_indices.push(b);
                chunk_indices.push(d);
                chunk_indices.push(c);
            }
        }

        if !chunk_indices.is_empty() {
            chunks.push(Mesh {
                vertices: chunk_verts,
                indices: chunk_indices,
                texture: None,
            });
        }
        j_start = j_end;
    }

    GammaSurface {
        chunks,
        nx,
        ny,
        samples,
    }
}

/// Draws crisp dark coordinate lines (constant Re(z) and Im(z)) directly draped on the 3D surface,
/// matching the fine mesh lines in Matharium's visualization.
pub fn draw_draped_surface_grid(surface: &GammaSurface, cfg: &SurfaceConfig) {
    if !cfg.show_surface_grid {
        return;
    }
    let stride = surface.nx + 1;
    let lift = vec3(0.0, 0.008, 0.0);

    // Draw lines roughly every 0.5 units in Re and Im
    let line_col = Color::new(0.08, 0.09, 0.12, 0.42);
    let major_col = Color::new(0.06, 0.07, 0.10, 0.68);

    // Constant-Im lines (running along Re)
    let im_step = 0.5_f32;
    let k0 = (cfg.im_min / im_step).ceil() as i32;
    let k1 = (cfg.im_max / im_step).floor() as i32;
    for k in k0..=k1 {
        let im_target = k as f32 * im_step;
        let v = (im_target - cfg.im_min) / (cfg.im_max - cfg.im_min);
        let j = ((v * surface.ny as f32).round() as usize).min(surface.ny);
        let col = if k % 2 == 0 { major_col } else { line_col };
        for i in 0..surface.nx {
            let s0 = &surface.samples[j * stride + i];
            let s1 = &surface.samples[j * stride + i + 1];
            if (s0.y - s1.y).abs() < 1.2 {
                draw_line_3d(s0.pos + lift, s1.pos + lift, col);
            }
        }
    }

    // Constant-Re lines (running along Im)
    let re_step = 0.5_f32;
    let m0 = (cfg.re_min / re_step).ceil() as i32;
    let m1 = (cfg.re_max / re_step).floor() as i32;
    for m in m0..=m1 {
        let re_target = m as f32 * re_step;
        let u = (re_target - cfg.re_min) / (cfg.re_max - cfg.re_min);
        let i = ((u * surface.nx as f32).round() as usize).min(surface.nx);
        let col = if m % 2 == 0 { major_col } else { line_col };
        for j in 0..surface.ny {
            let s0 = &surface.samples[j * stride + i];
            let s1 = &surface.samples[(j + 1) * stride + i];
            if (s0.y - s1.y).abs() < 1.2 {
                draw_line_3d(s0.pos + lift, s1.pos + lift, col);
            }
        }
    }
}
