mod complex_gamma;
mod mesh;

use std::f64::consts::PI;

use egui_macroquad::egui;
use macroquad::prelude::*;

use crate::complex_gamma::{gamma, map_height, phase_color, C64, HeightMode, Palette};
use crate::mesh::{
    build_gamma_surface, draw_draped_surface_grid, math_to_world, GammaSurface, SurfaceConfig,
};

struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    distance: f32,
    target: Vec3,
}

impl OrbitCamera {
    fn new() -> Self {
        Self {
            yaw: 0.58,
            pitch: 0.44,
            distance: 10.8,
            target: vec3(-0.55, 1.10, 0.0),
        }
    }

    fn position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        vec3(
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
            self.distance * cp * self.yaw.cos(),
        ) + self.target
    }

    fn camera3d(&self) -> Camera3D {
        Camera3D {
            position: self.position(),
            up: vec3(0.0, 1.0, 0.0),
            target: self.target,
            fovy: 40f32.to_radians(),
            aspect: Some(screen_width() / screen_height().max(1.0)),
            projection: Projection::Perspective,
            z_near: 0.1,
            z_far: 120.0,
            ..Default::default()
        }
    }

    fn view_proj(&self) -> Mat4 {
        let view = Mat4::look_at_rh(self.position(), self.target, vec3(0.0, 1.0, 0.0));
        let proj = Mat4::perspective_rh(
            40f32.to_radians(),
            screen_width() / screen_height().max(1.0),
            0.1,
            120.0,
        );
        proj * view
    }
}

fn project_to_screen(p: Vec3, vp: Mat4) -> Option<egui::Pos2> {
    let c = vp * vec4(p.x, p.y, p.z, 1.0);
    if c.w <= 0.05 {
        return None;
    }
    let ndc_x = c.x / c.w;
    let ndc_y = c.y / c.w;
    if ndc_x < -1.15 || ndc_x > 1.15 || ndc_y < -1.15 || ndc_y > 1.15 {
        return None;
    }
    Some(egui::pos2(
        (ndc_x + 1.0) * 0.5 * screen_width(),
        (1.0 - ndc_y) * 0.5 * screen_height(),
    ))
}

fn draw_base_grid(cfg: &SurfaceConfig) {
    let grid_col = Color::new(0.28, 0.34, 0.48, 0.25);
    let major_col = Color::new(0.45, 0.52, 0.68, 0.45);

    let x0 = cfg.re_min.ceil() as i32;
    let x1 = cfg.re_max.floor() as i32;
    for x in x0..=x1 {
        let col = if x == 0 { major_col } else { grid_col };
        draw_line_3d(
            math_to_world(x as f32, 0.0, cfg.im_min, cfg.height_scale),
            math_to_world(x as f32, 0.0, cfg.im_max, cfg.height_scale),
            col,
        );
    }

    let z0 = cfg.im_min.ceil() as i32;
    let z1 = cfg.im_max.floor() as i32;
    for z in z0..=z1 {
        let col = if z == 0 { major_col } else { grid_col };
        draw_line_3d(
            math_to_world(cfg.re_min, 0.0, z as f32, cfg.height_scale),
            math_to_world(cfg.re_max, 0.0, z as f32, cfg.height_scale),
            col,
        );
    }
}

fn draw_real_axis_curve(cfg: &SurfaceConfig) {
    let steps = 540;
    let mut prev: Option<(Vec3, f32)> = None;
    let lift = 0.015;
    let curve_cap = cfg.max_height * 0.74;

    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = cfg.re_min + t * (cfg.re_max - cfg.re_min);
        let g = gamma(C64::new(x as f64, 0.0));
        let mag = g.abs();
        let y = map_height(mag, cfg.max_height, cfg.height_mode);

        if !mag.is_finite() || y >= curve_cap {
            prev = None;
            continue;
        }

        let pos = math_to_world(x, y, 0.0, cfg.height_scale) + vec3(0.0, lift, 0.0);
        if let Some((p_prev, y_prev)) = prev {
            if (y - y_prev).abs() < 0.75 {
                draw_line_3d(p_prev, pos, Color::new(1.0, 0.96, 0.88, 0.88));
            }
        }
        prev = Some((pos, y));
    }
}

struct Landmark {
    x: f64,
    label: &'static str,
    color: Color,
}

const LANDMARKS: [Landmark; 5] = [
    Landmark {
        x: 0.5,
        label: "Γ(1/2) = √π",
        color: Color::new(1.0, 0.96, 0.86, 1.0),
    },
    Landmark {
        x: 1.0,
        label: "Γ(1) = 1",
        color: Color::new(1.0, 0.84, 0.52, 1.0),
    },
    Landmark {
        x: 2.0,
        label: "Γ(2) = 1",
        color: Color::new(1.0, 0.84, 0.52, 1.0),
    },
    Landmark {
        x: 3.0,
        label: "Γ(3) = 2",
        color: Color::new(1.0, 0.84, 0.52, 1.0),
    },
    Landmark {
        x: 4.0,
        label: "Γ(4) = 6",
        color: Color::new(1.0, 0.72, 0.42, 1.0),
    },
];

fn draw_landmark_spheres(cfg: &SurfaceConfig) {
    for lm in &LANDMARKS {
        let x = lm.x as f32;
        if x < cfg.re_min || x > cfg.re_max {
            continue;
        }
        let g = gamma(C64::new(lm.x, 0.0));
        let y = map_height(g.abs(), cfg.max_height, cfg.height_mode);
        let p = math_to_world(x, y, 0.0, cfg.height_scale) + vec3(0.0, 0.025, 0.0);
        draw_sphere(p, 0.055, None, lm.color);
    }
}

fn draw_probe(cfg: &SurfaceConfig, probe_z: C64) {
    let g0 = gamma(probe_z);
    let z1 = C64::new(probe_z.re + 1.0, probe_z.im);
    let g1 = gamma(z1);

    let y0 = map_height(g0.abs(), cfg.max_height, cfg.height_mode);
    let y1 = map_height(g1.abs(), cfg.max_height, cfg.height_mode);

    let p0 = math_to_world(probe_z.re as f32, y0, probe_z.im as f32, cfg.height_scale) + vec3(0.0, 0.03, 0.0);
    let p1 = math_to_world(z1.re as f32, y1, z1.im as f32, cfg.height_scale) + vec3(0.0, 0.03, 0.0);

    let c0 = Color::new(0.98, 0.98, 1.0, 1.0);
    let c1 = Color::new(1.0, 0.65, 0.45, 1.0);

    draw_sphere(p0, 0.065, None, c0);
    draw_sphere(p1, 0.065, None, c1);

    let segs = 28;
    let arc_lift = 0.45;
    let mut prev = p0;
    for i in 1..=segs {
        let t = i as f32 / segs as f32;
        let p = p0.lerp(p1, t) + vec3(0.0, (t * std::f32::consts::PI).sin() * arc_lift, 0.0);
        let col = Color::new(
            c0.r + (c1.r - c0.r) * t,
            c0.g + (c1.g - c0.g) * t,
            c0.b + (c1.b - c0.b) * t,
            0.92,
        );
        draw_line_3d(prev, p, col);
        prev = p;
    }
}

fn draw_egui_phase_legend(painter: &egui::Painter, palette: Palette) {
    let cx = screen_width() - 120.0;
    let cy = 62.0;
    let outer = 20.0_f32;
    let inner = 12.5_f32;
    let segments = 64;

    for i in 0..segments {
        let a0 = (i as f32 / segments as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segments as f32) * std::f32::consts::TAU;
        let arg = ((i as f64 + 0.5) / segments as f64) * 2.0 * PI - PI;
        let rgb = phase_color(arg, palette);
        let col = egui::Color32::from_rgb(
            (rgb[0] * 255.0) as u8,
            (rgb[1] * 255.0) as u8,
            (rgb[2] * 255.0) as u8,
        );

        let p0 = egui::pos2(cx + a0.cos() * inner, cy - a0.sin() * inner);
        let p1 = egui::pos2(cx + a0.cos() * outer, cy - a0.sin() * outer);
        let p2 = egui::pos2(cx + a1.cos() * outer, cy - a1.sin() * outer);
        let p3 = egui::pos2(cx + a1.cos() * inner, cy - a1.sin() * inner);

        painter.add(egui::Shape::convex_polygon(
            vec![p0, p1, p2, p3],
            col,
            egui::Stroke::NONE,
        ));
    }

    let text_col = egui::Color32::from_rgb(205, 212, 224);
    painter.text(
        egui::pos2(cx + outer + 10.0, cy),
        egui::Align2::LEFT_CENTER,
        "arg Γ",
        egui::FontId::proportional(14.0),
        text_col,
    );
    painter.text(
        egui::pos2(cx - outer, cy + outer + 14.0),
        egui::Align2::LEFT_TOP,
        "height |Γ|",
        egui::FontId::proportional(14.0),
        egui::Color32::from_rgb(175, 184, 200),
    );
}

fn draw_egui_labels(
    ctx: &egui::Context,
    cfg: &SurfaceConfig,
    vp: Mat4,
    show_landmarks: bool,
    show_poles: bool,
    show_probe: bool,
    show_legend: bool,
    probe_z: C64,
) {
    let painter = ctx.layer_painter(egui::LayerId::new(
        egui::Order::Background,
        egui::Id::new("gamma_labels"),
    ));

    if show_poles {
        let min_n = cfg.re_min.ceil() as i32;
        for n in min_n..=0 {
            let p3 = math_to_world(n as f32, cfg.max_height + 0.28, 0.0, cfg.height_scale);
            if let Some(p) = project_to_screen(p3, vp) {
                let lbl = if n < 0 {
                    format!("−{}", -n)
                } else {
                    "0".to_string()
                };
                painter.text(
                    p,
                    egui::Align2::CENTER_BOTTOM,
                    lbl,
                    egui::FontId::proportional(15.0),
                    egui::Color32::from_rgb(218, 222, 232),
                );
            }
        }
    }

    if show_landmarks {
        for (idx, lm) in LANDMARKS.iter().enumerate() {
            let x = lm.x as f32;
            if x < cfg.re_min || x > cfg.re_max {
                continue;
            }
            let g = gamma(C64::new(lm.x, 0.0));
            let y = map_height(g.abs(), cfg.max_height, cfg.height_mode);
            let p3 = math_to_world(x, y, 0.0, cfg.height_scale) + vec3(0.0, 0.03, 0.0);
            if let Some(p) = project_to_screen(p3, vp) {
                let col = egui::Color32::from_rgb(
                    (lm.color.r * 255.0) as u8,
                    (lm.color.g * 255.0) as u8,
                    (lm.color.b * 255.0) as u8,
                );
                let line_col = egui::Color32::from_rgba_unmultiplied(
                    (lm.color.r * 255.0) as u8,
                    (lm.color.g * 255.0) as u8,
                    (lm.color.b * 255.0) as u8,
                    165,
                );
                // Place landmark labels below-left with a clean leader line so they never collide with the probe
                let offset = match idx {
                    0 => egui::vec2(-32.0, 34.0), // Γ(1/2) = √π
                    1 => egui::vec2(-26.0, 30.0), // Γ(1) = 1
                    2 => egui::vec2(-18.0, 32.0), // Γ(2) = 1
                    3 => egui::vec2(12.0, 32.0),  // Γ(3) = 2
                    _ => egui::vec2(18.0, 26.0),  // Γ(4) = 6
                };
                let label_pos = p + offset;
                painter.line_segment(
                    [p, label_pos - egui::vec2(0.0, 6.0)],
                    egui::Stroke::new(1.0_f32, line_col),
                );
                painter.text(
                    label_pos + egui::vec2(1.0, 1.0),
                    egui::Align2::CENTER_TOP,
                    lm.label,
                    egui::FontId::proportional(13.5),
                    egui::Color32::from_black_alpha(195),
                );
                painter.text(
                    label_pos,
                    egui::Align2::CENTER_TOP,
                    lm.label,
                    egui::FontId::proportional(13.5),
                    col,
                );
            }
        }
    }

    if show_probe {
        let g0 = gamma(probe_z);
        let z1 = C64::new(probe_z.re + 1.0, probe_z.im);
        let g1 = gamma(z1);
        let y0 = map_height(g0.abs(), cfg.max_height, cfg.height_mode);
        let y1 = map_height(g1.abs(), cfg.max_height, cfg.height_mode);
        let p0 = math_to_world(probe_z.re as f32, y0, probe_z.im as f32, cfg.height_scale) + vec3(0.0, 0.04, 0.0);
        let p1 = math_to_world(z1.re as f32, y1, z1.im as f32, cfg.height_scale) + vec3(0.0, 0.04, 0.0);

        if let Some(s) = project_to_screen(p0, vp) {
            let txt = if g0.abs().is_finite() {
                format!("Γ({:.2}) = {:.3}", probe_z.re, g0.abs())
            } else {
                "Γ(z) = ∞".to_string()
            };
            let pos = s + egui::vec2(-8.0, -14.0);
            painter.text(
                pos + egui::vec2(1.0, 1.0),
                egui::Align2::RIGHT_BOTTOM,
                &txt,
                egui::FontId::proportional(14.0),
                egui::Color32::from_black_alpha(200),
            );
            painter.text(
                pos,
                egui::Align2::RIGHT_BOTTOM,
                txt,
                egui::FontId::proportional(14.0),
                egui::Color32::from_rgb(245, 248, 255),
            );
        }
        if let Some(s) = project_to_screen(p1, vp) {
            let txt = format!("Γ({:.2}) = {:.3}", z1.re, g1.abs());
            let pos = s + egui::vec2(10.0, -12.0);
            painter.text(
                pos + egui::vec2(1.0, 1.0),
                egui::Align2::LEFT_BOTTOM,
                &txt,
                egui::FontId::proportional(14.0),
                egui::Color32::from_black_alpha(200),
            );
            painter.text(
                pos,
                egui::Align2::LEFT_BOTTOM,
                txt,
                egui::FontId::proportional(14.0),
                egui::Color32::from_rgb(255, 175, 130),
            );
        }
    }

    if show_legend {
        draw_egui_phase_legend(&painter, cfg.palette);
    }

    // Minimal footer hint
    painter.text(
        egui::pos2(16.0, screen_height() - 14.0),
        egui::Align2::LEFT_BOTTOM,
        "Drag: Orbit  •  Right-Drag: Pan  •  Scroll: Zoom  •  Space: Auto-Orbit  •  H: Toggle UI  •  R: Reset",
        egui::FontId::proportional(12.5),
        egui::Color32::from_rgba_unmultiplied(180, 190, 210, 185),
    );
}

fn window_conf() -> Conf {
    Conf {
        window_title: "Complex Gamma Function — Γ(z)".to_owned(),
        window_width: 1280,
        window_height: 820,
        sample_count: 4,
        ..Default::default()
    }
}

#[macroquad::main(window_conf)]
async fn main() {
    let mut cfg = SurfaceConfig {
        re_min: -4.4,
        re_max: 3.6,
        im_min: -2.3,
        im_max: 2.3,
        max_height: 5.4,
        height_scale: 0.65,
        resolution: 160,
        palette: Palette::MathariumWarm,
        height_mode: HeightMode::SmoothShoulder,
        show_surface_grid: true,
        show_contours: false,
        alpha: 1.0,
    };

    let mut cam = OrbitCamera::new();
    let mut auto_orbit = false;
    let mut show_ui = true;
    let mut show_base_grid = false;
    let mut show_real_curve = true;
    let mut show_landmarks = true;
    let mut show_poles = true;
    let mut show_legend = true;

    let mut show_probe = true;
    let mut animate_probe = true;
    let mut probe_re = 0.99_f64;
    let mut probe_im = 0.0_f64;
    let mut anim_time = 0.0_f64;

    let mut gamma_surface: GammaSurface = build_gamma_surface(&cfg);
    let mut mesh_dirty = false;
    let mut last_mouse = mouse_position();

    loop {
        let dt = get_frame_time().min(0.05);

        if is_key_pressed(KeyCode::Space) {
            auto_orbit = !auto_orbit;
        }
        if is_key_pressed(KeyCode::R) {
            cam = OrbitCamera::new();
        }
        if is_key_pressed(KeyCode::H) {
            show_ui = !show_ui;
        }

        let vp = cam.view_proj();
        let probe_z = C64::new(probe_re, probe_im);
        let mut ui_wants_pointer = false;

        egui_macroquad::ui(|ctx| {
            draw_egui_labels(
                ctx,
                &cfg,
                vp,
                show_landmarks,
                show_poles,
                show_probe,
                show_legend,
                probe_z,
            );

            ui_wants_pointer = ctx.is_pointer_over_area() || ctx.is_using_pointer();

            if show_ui {
                egui::Window::new("Γ(z) Controls")
                    .default_pos(egui::pos2(14.0, 14.0))
                    .default_width(275.0)
                    .default_open(false)
                    .resizable(false)
                    .show(ctx, |ui| {
                        ui.label(
                            egui::RichText::new("Height: |Γ(z)|  •  Color: arg(Γ(z))")
                                .size(12.0)
                                .color(egui::Color32::from_rgb(200, 212, 235)),
                        );
                        ui.separator();

                        egui::CollapsingHeader::new("Domain & Mesh")
                            .default_open(true)
                            .show(ui, |ui| {
                                mesh_dirty |= ui
                                    .add(egui::Slider::new(&mut cfg.re_min, -5.5..=-1.5).text("Re min"))
                                    .changed();
                                mesh_dirty |= ui
                                    .add(egui::Slider::new(&mut cfg.re_max, 2.2..=5.2).text("Re max"))
                                    .changed();
                                let mut im_half = cfg.im_max;
                                if ui
                                    .add(egui::Slider::new(&mut im_half, 1.2..=4.5).text("±Im range"))
                                    .changed()
                                {
                                    cfg.im_min = -im_half;
                                    cfg.im_max = im_half;
                                    mesh_dirty = true;
                                }
                                mesh_dirty |= ui
                                    .add(egui::Slider::new(&mut cfg.max_height, 3.0..=10.0).text("Pole height"))
                                    .changed();
                                mesh_dirty |= ui
                                    .add(egui::Slider::new(&mut cfg.height_scale, 0.35..=1.10).text("Z scale"))
                                    .changed();
                                mesh_dirty |= ui
                                    .add(egui::Slider::new(&mut cfg.resolution, 80..=210).text("Resolution"))
                                    .changed();
                            });

                        egui::CollapsingHeader::new("Appearance")
                            .default_open(true)
                            .show(ui, |ui| {
                                egui::ComboBox::from_label("Palette")
                                    .selected_text(cfg.palette.name())
                                    .show_ui(ui, |ui| {
                                        for p in [
                                            Palette::MathariumWarm,
                                            Palette::SpectralPhase,
                                            Palette::OceanicCyclic,
                                        ] {
                                            if ui
                                                .selectable_value(&mut cfg.palette, p, p.name())
                                                .changed()
                                            {
                                                mesh_dirty = true;
                                            }
                                        }
                                    });
                                egui::ComboBox::from_label("Poles")
                                    .selected_text(cfg.height_mode.name())
                                    .show_ui(ui, |ui| {
                                        for m in [
                                            HeightMode::SmoothShoulder,
                                            HeightMode::LinearClamped,
                                            HeightMode::SoftLog,
                                        ] {
                                            if ui
                                                .selectable_value(&mut cfg.height_mode, m, m.name())
                                                .changed()
                                            {
                                                mesh_dirty = true;
                                            }
                                        }
                                    });
                                mesh_dirty |= ui
                                    .checkbox(&mut cfg.show_surface_grid, "Draped Re/Im grid")
                                    .changed();
                                mesh_dirty |= ui
                                    .checkbox(&mut cfg.show_contours, "Height contours")
                                    .changed();
                                ui.checkbox(&mut show_base_grid, "Reference floor grid");
                                ui.checkbox(&mut show_real_curve, "Real-axis curve Γ(x)");
                                ui.checkbox(&mut show_landmarks, "Factorial landmarks");
                                ui.checkbox(&mut show_poles, "Pole labels (0, −1, −2, …)");
                                ui.checkbox(&mut show_legend, "Phase legend");
                                ui.checkbox(&mut auto_orbit, "Auto-orbit [Space]");
                            });

                        egui::CollapsingHeader::new("Recurrence: Γ(z+1) = z·Γ(z)")
                            .default_open(true)
                            .show(ui, |ui| {
                                ui.checkbox(&mut show_probe, "Show recurrence probe");
                                ui.checkbox(&mut animate_probe, "Animate along real axis");
                                if !animate_probe {
                                    ui.add(egui::Slider::new(&mut probe_re, -2.5..=2.6).text("Re(z)"));
                                    ui.add(egui::Slider::new(&mut probe_im, -1.8..=1.8).text("Im(z)"));
                                }
                                let gz = gamma(probe_z);
                                let gz1 = gamma(C64::new(probe_z.re + 1.0, probe_z.im));
                                ui.monospace(format!("z = {:+.2} {:+.2}i", probe_z.re, probe_z.im));
                                if gz.abs().is_finite() {
                                    ui.monospace(format!("|Γ(z)|   = {:.3}", gz.abs()));
                                }
                                if gz1.abs().is_finite() {
                                    ui.monospace(format!("|Γ(z+1)| = {:.3}", gz1.abs()));
                                }
                            });

                        ui.separator();
                        ui.horizontal(|ui| {
                            ui.label(
                                egui::RichText::new(format!("FPS: {}", get_fps()))
                                    .size(11.0)
                                    .color(egui::Color32::from_rgb(135, 148, 172)),
                            );
                            if ui.button("Reset View [R]").clicked() {
                                cam = OrbitCamera::new();
                            }
                        });
                    });
            }
        });

        if mesh_dirty {
            gamma_surface = build_gamma_surface(&cfg);
            mesh_dirty = false;
        }

        // Camera controls
        let mouse = mouse_position();
        let dx = mouse.0 - last_mouse.0;
        let dy = mouse.1 - last_mouse.1;
        last_mouse = mouse;

        if !ui_wants_pointer {
            if is_mouse_button_down(MouseButton::Left) {
                auto_orbit = false;
                cam.yaw -= dx * 0.0065;
                cam.pitch = (cam.pitch + dy * 0.0065).clamp(-1.35, 1.48);
            } else if is_mouse_button_down(MouseButton::Right) {
                let forward = (cam.target - cam.position()).normalize();
                let right = forward.cross(vec3(0.0, 1.0, 0.0)).normalize();
                let up = right.cross(forward).normalize();
                let pan_scale = cam.distance * 0.0016;
                cam.target -= right * dx * pan_scale;
                cam.target += up * dy * pan_scale;
            }
            let scroll = mouse_wheel().1;
            if scroll.abs() > 0.0 {
                cam.distance = (cam.distance * (1.0 - scroll * 0.09)).clamp(3.2, 26.0);
            }
        }

        if auto_orbit {
            cam.yaw += dt * 0.16;
        }

        if animate_probe {
            anim_time += dt as f64;
            let s = (anim_time * 0.35).sin() * 0.5 + 0.5;
            probe_re = 0.45 + s * 2.15;
            probe_im = 0.0;
        }

        // Deep matte studio background
        clear_background(Color::new(0.055, 0.058, 0.068, 1.0));

        // 3D pass
        let c3d = cam.camera3d();
        set_camera(&c3d);

        if show_base_grid {
            draw_base_grid(&cfg);
        }
        for chunk in &gamma_surface.chunks {
            draw_mesh(chunk);
        }
        draw_draped_surface_grid(&gamma_surface, &cfg);

        if show_real_curve {
            draw_real_axis_curve(&cfg);
        }
        if show_landmarks {
            draw_landmark_spheres(&cfg);
        }
        if show_probe {
            draw_probe(&cfg, probe_z);
        }

        set_default_camera();
        egui_macroquad::draw();
        next_frame().await;
    }
}
