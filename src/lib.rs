//! Pure-Rust, zero-dependency heuristic policy for the JEPA dual-arm benchmark.
//!
//! The policy sees only 240x320 RGB frames (no joint angles, no object poses,
//! no privileged state) and emits either a camera request, a 14-DOF joint
//! target, or "done". It reconstructs object poses from pixels via
//! median-normalized color segmentation + planar back-projection, drives the
//! arms with an analytic planar 5-DOF IK, estimates blob orientation with PCA,
//! and executes a fixed per-task choreography (the JEPA letter task adds a
//! visual-servo retry loop and reacts to scripted block displacements).
//!
//! Structure:
//!   * free functions  — geometry / vision / kinematics primitives
//!   * [`Controller`]  — joint state + channel I/O + per-task choreography
//!   * [`Policy`]      — thread handle and C ABI shim used by the Python bridge
//!
//! Numeric expressions are kept identical to the tuned compact baseline so the
//! isolated-playback SHA-256 (and therefore every episode outcome) is preserved.

use std::f64::consts::PI;
use std::ptr::copy_nonoverlapping;
use std::slice::from_raw_parts;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread::{spawn, JoinHandle};

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

const HALF_PI: f64 = PI / 2.;

// Motion timing (policy-side target-stream shaping; env servo gains fixed).
const MOVE_MIN: usize = 30;   // min interpolation steps per move (fast mode)
const MOVE_RATE: f64 = 120.;  // steps per radian of joint travel (fast mode)
const GRIP_W: f64 = 40.;      // gripper travel weighting (fast mode)
const HOLD_NUM: usize = 20;   // fast-mode hold scaling numerator (/20)
const HOLD_DEN: usize = 20;
const SQRT1_2: f64 = 0.7071067812;

/// Rest pose for both arms: 6 joints + gripper (metres) per arm.
const PARK_JOINTS: [f64; 14] = [
    0.55, 0.28, -0.5, 0., 0.35, 0., 0.035, -0.55, 0.28, -0.5, 0., 0.35, 0., 0.035,
];

/// Arm base positions in the world XY plane (millimetres).
const ARM_BASES: [(f64, f64); 2] = [(-220., -260.), (220., -260.)];

/// Per-letter color moments used by [`blob_pose`] to disambiguate orientation.
const LETTER_COLOR_MOMENTS: [[f64; 6]; 4] = [
    [9.79, -9.8, -177., 488.6, -13930., -10205.],
    [-6.72, 0., -440., 0., -6796., 0.],
    [-6.82, 10.05, -78.4, 270.8, 13316., 4738.],
    [0., 1.97, -276.4, 0., 0., -10955.],
];

/// Per-letter goal offsets: pick/place geometry and wrist yaw for each slot.
const LETTER_GOAL_OFFSETS: [[f64; 7]; 4] = [
    [25., 17., HALF_PI, 14., 3., -0.5, -1.2],
    [-2., 35., PI, 14., 3., 2., 3.2],
    [-25., -24., HALF_PI, 14., 3., -0.9, -2.7],
    [0., 24., HALF_PI, 28., 10., -1.8, -0.4],
];

/// Systematic head-camera measurement bias per letter at the goal pose
/// (dx mm, dy mm, dyaw rad): top-surface parallax + shape-projection PCA skew.
/// Subtracted only in the acceptance test so a well-placed letter reads ~0.
const LETTER_MEAS_BIAS: [[f64; 3]; 4] = [
    [-1.129, -3.184, 0.04174],
    [2.156, -1.248, 0.0],
    [2.378, 2.639, 0.10415],
    [1.358, -3.138, 0.01662],
];

/// Head-camera back-projection matrix (origin, focal, axis terms).
const HEAD_CAMERA: CamMatrix = [0., -420., 650., 304.65, SQRT1_2, SQRT1_2, 0., 1.];

type Point = (f64, f64);
/// Pinhole camera model: [x0, y0, z0, f, ax, ay, bx, by].
type CamMatrix = [f64; 8];

// ---------------------------------------------------------------------------
// Geometry / vision / kinematics primitives
// ---------------------------------------------------------------------------

/// Wrap an angle to (-PI, PI].
fn wrap_angle(a: f64) -> f64 {
    (a + PI).rem_euclid(2. * PI) - PI
}

/// Mean of a point cloud (empty-safe).
fn centroid(pts: &[Point]) -> Point {
    let n = pts.len().max(1) as f64;
    (
        pts.iter().map(|p| p.0).sum::<f64>() / n,
        pts.iter().map(|p| p.1).sum::<f64>() / n,
    )
}

/// Back-project pixel (col, row) onto the world plane at height `z` (mm).
fn project_to_plane(cam: CamMatrix, col: f64, row: f64, z: f64) -> Point {
    let (u, v) = (col - 159.5, 119.5 - row);
    let (fw, dn) = (cam[3] * cam[4] + v * cam[5], cam[3] * cam[5] - v * cam[4]);
    let t = (cam[2] - z) / dn;
    (cam[0] + t * (u * cam[7] - fw * cam[6]), cam[1] + t * (u * cam[6] + fw * cam[7]))
}

/// Per-channel median over a sparse grid, used to normalize away lighting jitter.
fn median_normalize(img: &[u8]) -> [f64; 3] {
    let mut m = [1.; 3];
    for c in 0..3 {
        let mut v: Vec<u8> = (70..220)
            .step_by(8)
            .flat_map(|r| (40..280).step_by(12).map(move |x| img[(r * 320 + x) * 3 + c]))
            .collect();
        v.sort_unstable();
        m[c] = (v[v.len() / 2] as f64).max(1.);
    }
    m
}

/// Scan a pixel rectangle, calling `f` with normalized RGB and pixel coords.
fn scan_region(
    img: &[u8],
    norm: [f64; 3],
    r0: usize,
    r1: usize,
    c0: usize,
    c1: usize,
    mut f: impl FnMut([f64; 3], f64, f64),
) {
    for r in r0..r1 {
        for c in c0..c1 {
            let i = (r * 320 + c) * 3;
            f(
                [img[i] as f64 / norm[0], img[i + 1] as f64 / norm[1], img[i + 2] as f64 / norm[2]],
                c as f64,
                r as f64,
            );
        }
    }
}

/// Classify a normalized pixel into a JEPA letter color class (0..3).
fn classify_letter_color(p: [f64; 3]) -> Option<usize> {
    if p[2] > 1.45 * p[1] && p[2] > 2. * p[0] {
        Some(0)
    } else if p[1] > 1.6 * p[0] && p[1] > 1.5 * p[2] {
        Some(1)
    } else if p[0] > 2.2 * p[1] && p[0] > 2.2 * p[2] {
        Some(2)
    } else if p[0] > 2.5 * p[2] && p[1] > 2.2 * p[2] {
        Some(3)
    } else {
        None
    }
}

/// PCA-style blob pose: centroid + principal axis, resolved against color
/// moments `c`; with `o > 0` returns a point offset back from the leading edge.
fn blob_pose(pts: &[Point], c: [f64; 6], o: f64) -> (f64, f64, f64) {
    let ((mx, my), mut r2, mut i2, mut r3, mut i3) = (centroid(pts), 0., 0., 0., 0.);
    for &(x, y) in pts {
        let (dx, dy) = (x - mx, y - my);
        let (x2, y2) = (dx * dx - dy * dy, 2. * dx * dy);
        r2 += x2;
        i2 += y2;
        r3 += x2 * dx - y2 * dy;
        i3 += x2 * dy + y2 * dx;
    }
    let mut t = wrap_angle((i2.atan2(r2) - c[3].atan2(c[2])) * 0.5);
    let (s3, c3) = (-3. * t).sin_cos();
    if (r3 * c3 - i3 * s3) * c[4] + (r3 * s3 + i3 * c3) * c[5] < 0. {
        t = wrap_angle(t + PI);
    }
    let (st, ct) = t.sin_cos();
    if o > 0. {
        let u = pts.iter().map(|&(x, y)| (x - mx) * ct + (y - my) * st).fold(-1e9f64, f64::max) - o;
        (mx + u * ct, my + u * st, t)
    } else {
        (mx - (c[0] * ct - c[1] * st), my - (c[0] * st + c[1] * ct), t)
    }
}

/// Analytic planar 5-DOF IK for arm `a` to reach (x, y, z) with wrist yaw `yw`
/// and tool tilt `o` (radians). Returns 6 joint targets (joint 4 fixed at 0).
fn planar_ik(a: usize, x: f64, y: f64, z: f64, yw: f64, o: f64) -> [f64; 6] {
    let (dx, dy) = (x - ARM_BASES[a].0, y - ARM_BASES[a].1);
    let r = dx.hypot(dy);
    let q1 = (-dx).atan2(dy) - 1.4165 / r;
    let (er, ez) = (r - 219. * o.cos(), z - 123. + 219. * o.sin());
    let d2 = er * er + ez * ez;
    let l = ((144603. - d2) / 143492.).clamp(-1., 1.).acos();
    let (ar, ai) = (251.71 * l.cos() - 285.03, 251.71 * l.sin());
    let q2 = (ai * er - ar * ez).atan2(ar * er + ai * ez) - 0.101;
    let q3 = 0.2757 - l;
    let q5 = o - q2 - q3 + 0.0872;
    let q6 = if yw > 9.5 { PI } else if yw > 8. { 0. } else { wrap_angle(q1 - yw - HALF_PI) };
    [
        q1.clamp(-2.618, 2.618),
        q2.clamp(0., 3.14),
        q3.clamp(-2.697, 0.),
        0.,
        q5.clamp(-1.22, 1.22),
        q6,
    ]
}

/// Extra tool tilt needed when reaching far from an arm base (reach compensation).
fn reach_offset(a: usize, x: f64, y: f64) -> f64 {
    let d = (x - ARM_BASES[a].0).hypot(y - ARM_BASES[a].1) / 1e3;
    if d > 0.36 { ((d - 0.36) * 2.4).clamp(0.05, 0.32) } else { 0. }
}

// ---------------------------------------------------------------------------
// Controller: joint state, channel I/O, motion primitives, task choreography
// ---------------------------------------------------------------------------

struct Controller {
    /// Current joint state (14 DOF), updated after every committed move.
    q: [f64; 14],
    /// Fast motion timing for tasks whose contact dynamics tolerate it
    /// (jepa/marker); cube/airpods keep the conservative timing.
    fast: bool,
    /// Set once an external push is seen: disables fast transit so every
    /// post-push re-grasp/re-place settles at conservative timing.
    perturbed: bool,
    /// Sends actions/camera-requests to the FFI side.
    tx: SyncSender<(i32, [f64; 14])>,
    /// Receives RGB frames (or None on shutdown) from the FFI side.
    rx: Receiver<Option<Vec<u8>>>,
}

impl Controller {
    /// Smoothly interpolate to a target joint configuration and hold.
    /// `arm` 0/1 moves that arm; 2 parks both; 3 is a pure hold (no interpolation).
    /// Returns false only if the channel closed (shutdown).
    fn move_to(&mut self, arm: usize, joints: [f64; 6], grip: f64, hold: usize) -> bool {
        let mut d = self.q;
        if arm < 2 {
            d[arm * 7..arm * 7 + 6].copy_from_slice(&joints);
            d[arm * 7 + 6] = grip / 1e3;
        } else if arm == 2 {
            d = PARK_JOINTS;
        }
        let (min, rate, gw) = if self.fast { (MOVE_MIN, MOVE_RATE, GRIP_W) } else { (45, 140., 40.) };
        let mut dm = 0.0f64;
        for i in 0..14 {
            dm = dm.max((d[i] - self.q[i]).abs() * if i == 6 || i == 13 { gw } else { 1. });
        }
        let n = if arm == 3 { 0 } else { min.max((dm * rate).ceil() as usize) };
        for k in 1..=n {
            let u = k as f64 / n as f64;
            let f = u * u * (3. - 2. * u);
            let mut c = [0.; 14];
            for i in 0..14 {
                c[i] = self.q[i] + (d[i] - self.q[i]) * f;
            }
            if self.tx.send((3, c)).is_err() || self.rx.recv().ok().flatten().is_none() {
                return false;
            }
        }
        self.q = d;
        let hold = if self.fast { hold * HOLD_NUM / HOLD_DEN } else { hold };
        for _ in 0..hold {
            if self.tx.send((3, self.q)).is_err() || self.rx.recv().ok().flatten().is_none() {
                return false;
            }
        }
        true
    }

    /// Request a camera frame (0 head, 1 wrist0, 2 wrist1).
    fn request_frame(&self, cam: i32) -> Option<Vec<u8>> {
        self.tx.send((cam, [0.; 14])).ok()?;
        self.rx.recv().ok()?
    }

    /// Move arm `a` so its tool reaches (x, y, z) at wrist yaw `yw`, tilt `o`.
    fn move_ik(&mut self, a: usize, x: f64, y: f64, z: f64, yw: f64, grip: f64, o: f64, hold: usize) -> bool {
        self.move_to(a, planar_ik(a, x, y, z, yw, o), grip, hold)
    }

    /// Park arm `a` at its rest joints with gripper open.
    fn park_arm(&mut self, a: usize, hold: usize) -> bool {
        self.move_to(
            a,
            [
                PARK_JOINTS[a * 7],
                PARK_JOINTS[a * 7 + 1],
                PARK_JOINTS[a * 7 + 2],
                PARK_JOINTS[a * 7 + 3],
                PARK_JOINTS[a * 7 + 4],
                PARK_JOINTS[a * 7 + 5],
            ],
            35.,
            hold,
        )
    }

    /// Approach above (x, y), descend to z, close gripper g0->g1, lift back to zh.
    fn grasp(&mut self, a: usize, x: f64, y: f64, z: f64, zh: f64, yw: f64, g0: f64, g1: f64, o: f64) -> bool {
        self.move_ik(a, x, y, zh, yw, g0, o, 15)
            && self.move_ik(a, x, y, z, yw, g0, o, 15)
            && self.move_ik(a, x, y, z, yw, g1, o, 25)
            && self.move_ik(a, x, y, zh, yw, g1, o, 15)
    }

    /// Hover arm `a` above (x, y) and return the wrist-camera projection matrix.
    fn wrist_camera_matrix(&mut self, a: usize, x: f64, y: f64, grip: f64) -> Option<CamMatrix> {
        let (dx, dy) = (x - ARM_BASES[a].0, y - ARM_BASES[a].1);
        let r = dx.hypot(dy);
        let (bk, zh, oo) = if r > 390. { (65., 130., 1.24) } else { (51., 145., 1.29) };
        let (hx, hy) = (x - dx / r * bk, y - dy / r * bk);
        let jj = planar_ik(a, hx, hy, zh, 9., oo);
        if !self.move_to(a, jj, grip, 55) {
            return None;
        }
        let (sn, cn) = jj[0].sin_cos();
        let (t1, t2) = (PI - 0.10095 - jj[1], 0.17471 - jj[1] - jj[2]);
        let (rw, zw) = (
            285.031 * t1.cos() + 251.714 * t2.cos(),
            123. + 285.031 * t1.sin() + 251.714 * t2.sin(),
        );
        let oa = jj[4] + jj[1] + jj[2] - 0.08725;
        let (so, co) = oa.sin_cos();
        let (cr, cz, an) = (rw + 123. * co + 62. * so, zw - 123. * so + 62. * co, HALF_PI - oa - 0.20944);
        Some([
            ARM_BASES[a].0 - cr * sn - 1.4165 * cn,
            ARM_BASES[a].1 + cr * cn - 1.4165 * sn,
            cz,
            246.04,
            an.sin(),
            an.cos(),
            sn,
            cn,
        ])
    }

    /// Yellow letter-block pixels projected to the z=57 mm plane (head camera).
    fn yellow_blocks(&self, img: &[u8], norm: [f64; 3]) -> Vec<Point> {
        let mut v = vec![];
        scan_region(img, norm, 60, 235, 15, 305, |p, c, r| {
            if (c < 40. || c > 280.) && r > 195. {
                return;
            }
            if p[0] > 0.8 && p[1] > 0.68 && p[2] < 0.42 {
                v.push(project_to_plane(HEAD_CAMERA, c, r, 57.));
            }
        });
        v
    }

    /// Main entry: park, look, dispatch to the task identified by scene color.
    fn run(&mut self) {
        if self.rx.recv().ok().flatten().is_none() || !self.move_to(3, [0.; 6], 0., 40) {
            return;
        }
        let Some(img) = self.request_frame(0) else { return };
        let norm = median_normalize(&img);

        if norm[2] > 1.35 * norm[0] {
            // Blue table => airpods_insertion.
            self.fast = false;
            self.task_airpods(&img, norm);
        } else {
            let yp = self.yellow_blocks(&img, norm);
            let (mut x0, mut x1) = (1e9f64, -1e9f64);
            scan_region(&img, norm, 60, 235, 15, 305, |p, c, r| {
                if (c < 40. || c > 280.) && r > 195. {
                    return;
                }
                if p[0].max(p[1]).max(p[2]) - p[0].min(p[1]).min(p[2]) > 0.3 {
                    let x = project_to_plane(HEAD_CAMERA, c, r, 25.).0;
                    x0 = x0.min(x);
                    x1 = x1.max(x);
                }
            });
            if yp.len() > 35 && x1 - x0 < 165. {
                self.fast = false;
                self.task_cube_turn(&yp);
            } else if yp.len() > 35 {
                // jepa/perturbation: precision-critical placement under fixed
                // servo gains needs conservative timing (fast interp loses mm).
                self.fast = false;
                self.task_jepa(img);
            } else {
                self.fast = true;
                self.task_marker(&img, norm);
            }
        }
        let _ = self.tx.send((4, [0.; 14]));
    }

    // -- airpods_insertion --------------------------------------------------
    fn task_airpods(&mut self, img: &[u8], norm: [f64; 3]) {
        let (mut l, mut r) = (vec![], vec![]);
        scan_region(img, norm, 65, 230, 25, 295, |p, x, y| {
            if p[0] > 2.4 && p[1] > 1.4 {
                let q = project_to_plane(HEAD_CAMERA, x, y, 15.);
                if q.0 < 0. { l.push(q); } else { r.push(q); }
            }
        });
        let (bp, cp) = (centroid(&l), centroid(&r));
        let Some(cm) = self.wrist_camera_matrix(1, cp.0, cp.1, 35.) else { return };
        let Some(img) = self.request_frame(2) else { return };
        let (m, mut dp, mut dw) = (median_normalize(&img), vec![], vec![]);
        scan_region(&img, m, 10, 205, 10, 310, |p, c, r| {
            let q = project_to_plane(cm, c, r, 2.);
            if (q.0 - cp.0).hypot(q.1 - cp.1) > 78. { return; }
            if p[0] > 1.7 && p[0] < 4.2 && p[2] < 0.72 { dp.push(q); }
            if p[0] < 2.25 && p[2] < 0.45 { dw.push(project_to_plane(cm, c, r, 30.)); }
        });
        let mut bs = (1e9, 0., cp.0, cp.1);
        for k in -45..=45 {
            let a = k as f64 * 0.02;
            let (sa, ca) = a.sin_cos();
            let (mut u0, mut u1, mut v0, mut v1) = (1e9f64, -1e9f64, 1e9f64, -1e9f64);
            for &(x, y) in &dp {
                let (u, v) = (x * ca + y * sa, -x * sa + y * ca);
                u0 = u0.min(u); u1 = u1.max(u); v0 = v0.min(v); v1 = v1.max(v);
            }
            let e = ((u1 - u0) - 90.).abs() + ((v1 - v0) - 68.).abs();
            if e < bs.0 {
                let (uc, vc) = (0.5 * (u0 + u1), v0 + 33.2);
                bs = (e, a, uc * ca - vc * sa, uc * sa + vc * ca);
            }
        }
        let (a, mut cx, mut cy) = (bs.1, bs.2, bs.3);
        let (sa, ca) = a.sin_cos();
        let ct = |sd: f64| -> Vec<Point> {
            let (sx, sy) = (cx + sd * 15. * ca, cy + sd * 15. * sa);
            dw.iter().copied().filter(|&(x, y)| (x - sx).hypot(y - sy) < 7.).collect()
        };
        let (wl, wr_) = (ct(-1.), ct(1.));
        let (em, wp) = if wl.len() > wr_.len() { (-1., wl) } else { (1., wr_) };
        let (mut sx, mut sy) = (cx + em * 15. * ca, cy + em * 15. * sa);
        if wp.len() >= 15 {
            let q = centroid(&wp);
            sx = q.0; sy = q.1; cx = sx - em * 15. * ca; cy = sy - em * 15. * sa;
        }
        if !self.park_arm(1, 10) { return; }
        let Some(cm) = self.wrist_camera_matrix(0, bp.0, bp.1, 25.) else { return };
        let Some(img) = self.request_frame(1) else { return };
        let (m, mut pt) = (median_normalize(&img), vec![]);
        scan_region(&img, m, 10, 230, 10, 310, |p, c, r| {
            if p[0] > 3.2 && p[1] > 1.7 {
                let q = project_to_plane(cm, c, r, 7.);
                if (q.0 - bp.0).hypot(q.1 - bp.1) < 55. { pt.push(q); }
            }
        });
        let (bx, by, dr) = blob_pose(&pt, [0., 0., 1., 0., -1., 0.], 21.);
        if !self.grasp(0, bx, by, 10., 90., dr, 16., 1., HALF_PI) { return; }
        if !self.move_to(0, [-0.2911, 1.5469, -0.7758, -1.0159, 0.9222, -1.1991], 1., 25) { return; }
        if !self.move_to(1, [0.0572, 1.4343, -0.8414, 0.8672, 1.1833, -1.9089], 22., 15) { return; }
        if !self.move_to(1, [0.1997, 1.5079, -0.7718, 0.9664, 1.0015, -1.9548], 22., 15) { return; }
        if !self.move_to(1, [0.1997, 1.5079, -0.7718, 0.9664, 1.0015, -1.9548], 4., 25) { return; }
        if !self.move_to(0, [-0.2911, 1.5469, -0.7758, -1.0159, 0.9222, -1.1991], 18., 15) { return; }
        if !self.move_to(0, [-0.1386, 1.451, -0.8381, -0.894, 1.1159, -1.2651], 18., 10) { return; }
        if !self.park_arm(0, 10) { return; }
        let (sn, cn) = (-(sx - 220.)).atan2(sy + 260.).sin_cos();
        let (ex, ey) = (sx + 3.1 * sn + 0.2 * cn, sy - 3.1 * cn + 0.2 * sn);
        for &(z, g) in &[(105., 4.), (72., 4.), (44., 4.), (44., 15.), (105., 15.)] {
            if !self.move_ik(1, ex, ey, z, 9., g, HALF_PI - 0.145, 25) { return; }
        }
        for &(v, z, g) in &[(38., 105., 4.), (38., 58., 4.), (12., 55., 4.), (-14., 47., 4.), (-14., 115., 25.)] {
            if !self.move_ik(1, cx - v * sa, cy + v * ca, z, wrap_angle(a + PI), g, HALF_PI, 15) { return; }
        }
        self.move_to(2, [0.; 6], 0., 500);
    }

    // -- cube_turn ----------------------------------------------------------
    fn task_cube_turn(&mut self, yp: &[Point]) {
        let (mut cx, mut cy) = centroid(yp);
        let (mut r4, mut i4) = (0., 0.);
        for &(x, y) in yp {
            let (dx, dy) = (x - cx, y - cy);
            let (x2, y2) = (dx * dx - dy * dy, 2. * dx * dy);
            r4 += x2 * x2 - y2 * y2;
            i4 += 2. * x2 * y2;
        }
        let a = (-i4).atan2(-r4) / 4.;
        let (sa, ca, or) = (a.sin(), a.cos(), (cx, cy));
        let rl = (cx + 9.5 * sa - ARM_BASES[0].0).hypot(cy - 9.5 * ca - ARM_BASES[0].1) > 415.;
        if rl {
            let p = reach_offset(1, or.0, or.1);
            cx -= 80.; cy -= 50.;
            if !self.grasp(1, or.0, or.1, 31. + 12. * p, 85., wrap_angle(a + HALF_PI), 35., 15., HALF_PI - p) { return; }
            if !self.grasp(1, cx, cy, 31., 85., wrap_angle(a + HALF_PI), 15., 35., HALF_PI) { return; }
            if !self.park_arm(1, 10) { return; }
        }
        let (bx, by) = (cx + 9.5 * sa, cy - 9.5 * ca);
        let (p, zh) = (reach_offset(0, bx, by), if (bx - ARM_BASES[0].0).hypot(by - ARM_BASES[0].1) > 400. { 75. } else { 88. });
        let (ex_, ey_) = (cx + 6.2 * sa - 24. * p * ca - 14. * p * sa, cy - 6.2 * ca - 24. * p * sa + 14. * p * ca);
        if !self.grasp(0, bx, by, 31., zh, wrap_angle(a + HALF_PI), 35., 10., HALF_PI - p) { return; }
        if !self.move_to(0, [-0.2627, 1.5691, -0.7432, -1.0418, 0.9123, -1.126], 10., 25) { return; }
        let (ca_, mut cr) = (
            [-0.0096, 1.3949, -0.8731, 0.8318, 1.22, 1.2476],
            [0.217, 1.4996, -0.7552, 0.9763, 0.9855, 1.1879],
        );
        if !self.move_to(1, ca_, 35., 15) { return; }
        if !self.move_to(1, cr, 35., 15) { return; }
        if !self.move_to(1, cr, 10., 30) { return; }
        for &t in &[0.825, 1.63, 1.73, 1.81, 1.73] {
            cr[5] = 1.1879 - t;
            if !self.move_to(1, cr, 10., 30) { return; }
        }
        if !self.move_to(1, cr, 35., 20) { return; }
        if !self.move_to(1, ca_, 35., 10) { return; }
        if !self.park_arm(1, 10) { return; }
        if !self.grasp(0, ex_, ey_, 31. + 12. * p, zh, wrap_angle(a + HALF_PI), 10., 35., HALF_PI - p) { return; }
        if rl {
            self.move_to(2, [0.; 6], 0., 40);
            let Some(img) = self.request_frame(0) else { return };
            let (nx, ny) = centroid(&self.yellow_blocks(&img, median_normalize(&img)));
            let p = reach_offset(1, or.0, or.1);
            if !self.grasp(1, nx - 9.5 * sa, ny + 9.5 * ca, 31., 85., wrap_angle(a + HALF_PI), 35., 15., HALF_PI) { return; }
            if !self.grasp(1, or.0 + 5. * sa, or.1 - 5. * ca, 31. + 12. * p, 85., wrap_angle(a + HALF_PI), 15., 35., HALF_PI - p) { return; }
        }
        // Closed-loop placement: after the flip only the 6 base stickers remain
        // on top, so their centroid sits at the cube's original grasp point
        // (center + 9.5 mm along local -Y). Re-measure and nudge rigidly if the
        // drift exceeds 5 mm (scoring limit 10 mm). Unity gain: translating the
        // wrist by the measured error moves the cube by exactly that error.
        let (tgx, tgy) = (or.0 + 9.5 * sa, or.1 - 9.5 * ca);
        for _ in 0..2 {
            self.move_to(2, [0.; 6], 0., 40);
            let Some(img) = self.request_frame(0) else { return };
            let all: Vec<Point> = self.yellow_blocks(&img, median_normalize(&img));
            let tight: Vec<Point> = all.iter().copied().filter(|&(x, y)| (x - tgx).hypot(y - tgy) < 45.).collect();
            let pts: Vec<Point> = if tight.len() >= 50 { tight } else { all.into_iter().filter(|&(x, y)| (x - tgx).hypot(y - tgy) < 160.).collect() };
            if pts.len() < 50 { break; }
            let (nx, ny) = centroid(&pts);
            let (ex, ey) = (tgx - nx, tgy - ny);
            if ex.hypot(ey) < 5. { break; }
            let p = reach_offset(0, nx, ny);
            let zh = if (nx - ARM_BASES[0].0).hypot(ny - ARM_BASES[0].1) > 400. { 75. } else { 88. };
            if !self.grasp(0, nx, ny, 31. + 12. * p, zh, wrap_angle(a + HALF_PI), 35., 10., HALF_PI - p) { return; }
            if !self.grasp(0, nx + ex, ny + ey, 31. + 12. * p, zh, wrap_angle(a + HALF_PI), 10., 35., HALF_PI - p) { return; }
            if !self.park_arm(0, 10) { return; }
        }
        self.move_to(2, [0.; 6], 0., 500);
    }

    // -- jepa / jepa_perturbation ------------------------------------------
    fn task_jepa(&mut self, mut img: Vec<u8>) {
        let (mut ph, mut st) = (vec![], 0);
        let mut tries = [0usize; 4];
        for _ in 0..30 {
            // React to a scripted displacement: large head-frame change => re-look.
            if !ph.is_empty()
                && ph.chunks_exact(3).zip(img.chunks_exact(3))
                    .filter(|(a, b)| {
                        (a[0] as i32 - b[0] as i32).abs() + (a[1] as i32 - b[1] as i32).abs() + (a[2] as i32 - b[2] as i32).abs() > 55
                    })
                    .count() > 140
            {
                // External push detected: drop to conservative timing so the
                // re-grasp/re-place settles precisely (fast holds skip settling).
                self.fast = false;
                self.perturbed = true;
                ph = img;
                if !self.move_to(3, [0.; 6], 0., 100) { return; }
                let Some(x) = self.request_frame(0) else { return };
                img = x;
                continue;
            }
            ph = img.clone();
            let (m, mut gp) = (median_normalize(&img), [vec![], vec![], vec![], vec![]]);
            scan_region(&img, m, 15, 238, 2, 318, |p, c, r| {
                if (c < 38. || c > 282.) && r > 198. { return; }
                if let Some(i) = classify_letter_color(p) {
                    let q = project_to_plane(HEAD_CAMERA, c, r, 6.);
                    if q.1 < 320. && q.1 > -160. && q.0.abs() < 420. { gp[i].push(q); }
                }
            });
            let mut fd = [None; 4];
            for i in 0..4 {
                if gp[i].len() >= 20 { fd[i] = Some(blob_pose(&gp[i], LETTER_COLOR_MOMENTS[i], 0.)); }
            }
            let mut pf = None;
            for i in 0..4 {
                if let Some((x, y, a)) = fd[i] {
                    let ac = wrap_angle(a - LETTER_MEAS_BIAS[i][2]);
                    let e_ = (x - (90. * i as f64 - 135.)).hypot(y + 75.);
                    if e_ > 20. { tries[i] = 0; }  // external displacement => fresh retry budget
                    if tries[i] < 6 && (e_ > 5.0 || ac.abs() > 0.08) {
                        pf = Some((i, x, y));
                        break;
                    }
                }
            }
            let Some((i, x, y)) = pf else {
                if st < 2 {
                    st += 1;
                    if !self.move_to(3, [0.; 6], 0., 140) { return; }
                    let Some(x) = self.request_frame(0) else { return };
                    img = x;
                    continue;
                }
                self.move_to(3, [0.; 6], 0., 400);
                break;
            };
            st = 0;
            tries[i] += 1;
            let (gx, gy, a) = (90. * i as f64 - 135., -75., if x < 0. { 0 } else { 1 });
            let ry = if i == 0 && fd[1].map_or(true, |p| p.1 > 0.) { -65. } else { 45. };
            let (tx_, ty_) = if (gx - ARM_BASES[a].0).hypot(gy - ARM_BASES[a].1) > 360. {
                (if a == 1 { -30. } else { 30. }, ry)
            } else {
                (gx, gy)
            };
            let Some(cm) = self.wrist_camera_matrix(a, x, y, 35.) else { return };
            let mut p0 = (x, y);
            let mut ok = true;
            let mut pt = vec![];
            for step in 0..2 {
                let Some(w) = self.request_frame(1 + a as i32) else { return };
                pt.clear();
                scan_region(&w, median_normalize(&w), 5, 235, 5, 315, |p, c, r| {
                    if classify_letter_color(p) == Some(i) {
                        let q = project_to_plane(cm, c, r, 6.);
                        if (q.0 - x).hypot(q.1 - y) < 70. { pt.push(q); }
                    }
                });
                if pt.len() < 80 { ok = false; break; }
                let q_ = centroid(&pt);
                if (q_.0 - p0.0).hypot(q_.1 - p0.1) > if step == 0 { 45. } else { 3. } { ok = false; break; }
                p0 = q_;
                if step == 0 && !self.move_to(3, [0.; 6], 0., 55) { return; }
            }
            if ok {
                let (bx, by, ba) = blob_pose(&pt, LETTER_COLOR_MOMENTS[i], 0.);
                let mut t = LETTER_GOAL_OFFSETS[i];
                if i == 1 && by > 135. { t[1] = -35.; }
                let (sa, ca) = ba.sin_cos();
                let (px, py, qx, qy) = (bx + t[0] * ca - t[1] * sa, by + t[0] * sa + t[1] * ca, tx_ + t[0] + t[5], ty_ + t[1] + t[6]);
                let (mut yp, mut yq) = (wrap_angle(ba + t[2]), wrap_angle(t[2]));
                if yp.abs() > PI * 0.75 && yq.abs() > HALF_PI { yp = wrap_angle(yp + PI); yq = wrap_angle(yq + PI); }
                let dp_ = (px - ARM_BASES[a].0).hypot(py - ARM_BASES[a].1);
                let po_ = if dp_ > 420. { HALF_PI - 0.14 } else { HALF_PI };
                if !self.move_ik(a, px, py, 72., yp, t[3], 1.25, 15) { return; }
                if !self.move_ik(a, px, py, 8., yp, t[3], po_, 15) { return; }
                if !self.move_ik(a, px, py, 8., yp, t[4], po_, 25) { return; }
                if !self.move_ik(a, px, py, 72., yp, t[4], 1.25, 15) { return; }
                if !self.move_ik(a, qx, qy, 72., yq, t[4], 1.25, 15) { return; }
                if !self.move_ik(a, qx, qy, 8., yq, t[4], HALF_PI, 25) { return; }
                if !self.move_ik(a, qx, qy, 8., yq, t[3], HALF_PI, 20) { return; }
                if !self.move_ik(a, qx, qy, 72., yq, t[3], 1.25, 15) { return; }
                if !self.park_arm(a, 65) { return; }
            } else if !self.park_arm(a, 160) {
                return;
            }
            ph.clear();
            let Some(x) = self.request_frame(0) else { return };
            img = x;
        }
        // Precision placement verification with the wrist camera. The head
        // camera carries a ~3 mm shape/parallax bias that can hide a 5-7 mm
        // placement error; the wrist view (short range, near-nadir) resolves it.
        // Re-place any letter outside the 5 mm / 5 deg scoring window. Use
        // conservative timing here so the precision re-place settles exactly.
        let was_fast = self.fast;
        self.fast = false;
        for i in 0..4 {
            let Some(img) = self.request_frame(0) else { return };
            let m = median_normalize(&img);
            let mut gp = vec![];
            scan_region(&img, m, 15, 238, 2, 318, |p, c, r| {
                if (c < 38. || c > 282.) && r > 198. { return; }
                if classify_letter_color(p) == Some(i) {
                    let q = project_to_plane(HEAD_CAMERA, c, r, 6.);
                    if q.1 < 320. && q.1 > -160. && q.0.abs() < 420. { gp.push(q); }
                }
            });
            if gp.len() < 20 { continue; }
            let (hx, hy, ha) = blob_pose(&gp, LETTER_COLOR_MOMENTS[i], 0.);
            // Correct the head view's per-letter shape/parallax bias before
            // judging confidence; uncorrected, a 5 mm error can read as ~2 mm
            // and slip past the gate. Bias-corrected, confident letters skip
            // the wrist hover (saves steps) and borderline ones get verified.
            let (hx, hy) = (hx - LETTER_MEAS_BIAS[i][0], hy - LETTER_MEAS_BIAS[i][1]);
            let he = (hx - (90. * i as f64 - 135.)).hypot(hy + 75.);
            if he < 3.5 && wrap_angle(ha - LETTER_MEAS_BIAS[i][2]).abs() < 0.05 { continue; }
            let a = if hx < 0. { 0 } else { 1 };
            let Some(cm) = self.wrist_camera_matrix(a, hx, hy, 35.) else { continue };
            let Some(w) = self.request_frame(1 + a as i32) else { continue };
            let mw = median_normalize(&w);
            let mut pt = vec![];
            scan_region(&w, mw, 5, 235, 5, 315, |p, c, r| {
                if classify_letter_color(p) == Some(i) {
                    let q = project_to_plane(cm, c, r, 6.);
                    if (q.0 - hx).hypot(q.1 - hy) < 70. { pt.push(q); }
                }
            });
            if pt.len() < 80 { continue; }
            let (wx, wy, wa) = blob_pose(&pt, LETTER_COLOR_MOMENTS[i], 0.);
            let (gx, gy) = (90. * i as f64 - 135., -75.);
            if (wx - gx).hypot(wy - gy) < 3.0 && wa.abs() < 0.06 { continue; }
            let t = LETTER_GOAL_OFFSETS[i];
            let (sa, ca) = wa.sin_cos();
            let (px, py) = (wx + t[0] * ca - t[1] * sa, wy + t[0] * sa + t[1] * ca);
            let (qx, qy) = (gx + t[0] + t[5], gy + t[1] + t[6]);
            let (yp, yq) = (wrap_angle(wa + t[2]), wrap_angle(t[2]));
            let dp_ = (px - ARM_BASES[a].0).hypot(py - ARM_BASES[a].1);
            let po_ = if dp_ > 420. { HALF_PI - 0.14 } else { HALF_PI };
            if !self.move_ik(a, px, py, 72., yp, t[3], 1.25, 15) { return; }
            if !self.move_ik(a, px, py, 8., yp, t[3], po_, 15) { return; }
            if !self.move_ik(a, px, py, 8., yp, t[4], po_, 25) { return; }
            if !self.move_ik(a, px, py, 72., yp, t[4], 1.25, 15) { return; }
            if !self.move_ik(a, qx, qy, 72., yq, t[4], 1.25, 15) { return; }
            if !self.move_ik(a, qx, qy, 8., yq, t[4], HALF_PI, 25) { return; }
            if !self.move_ik(a, qx, qy, 8., yq, t[3], HALF_PI, 20) { return; }
            if !self.move_ik(a, qx, qy, 72., yq, t[3], 1.25, 15) { return; }
            if !self.park_arm(a, 65) { return; }
        }
        self.fast = was_fast;
        self.move_to(2, [0.; 6], 0., 200);
    }

    // -- marker_insertion ---------------------------------------------------
    fn task_marker(&mut self, img: &[u8], norm: [f64; 3]) {
        let (mut g0, mut gr_, mut mp) = (240.0f64, vec![], [vec![], vec![]]);
        scan_region(img, norm, 60, 235, 15, 305, |p, c, r| {
            if (c < 42. || c > 278.) && r > 195. { return; }
            if p[1] > 1.18 * p[0] && p[1] > 1.06 * p[2] {
                let q = project_to_plane(HEAD_CAMERA, c, r, 88.);
                if q.1 > 90. { g0 = g0.min(r); gr_.push((r, q)); }
            } else if p[0] < 0.38 && p[1] < 0.38 && p[2] < 0.38 {
                let q = project_to_plane(HEAD_CAMERA, c, r, 13.);
                if q.0 < -40. && q.1 > -150. && q.1 < 130. { mp[0].push(q); }
            } else if p[0] > 1.35 * p[1] && p[0] > 1.35 * p[2] {
                let q = project_to_plane(HEAD_CAMERA, c, r, 13.);
                if q.0 > 40. && q.1 > -150. && q.1 < 130. { mp[1].push(q); }
            }
        });
        let gp: Vec<_> = gr_.into_iter().filter(|&(r, _)| r <= g0 + 12.).map(|(_, q)| q).collect();
        let (cx, cy) = centroid(&gp);
        let cy = cy - 11.;
        for i in 0..2 {
            let (mx, my) = centroid(&mp[i]);
            let Some(cm) = self.wrist_camera_matrix(i, mx, my, 30.) else { return };
            let Some(w) = self.request_frame(1 + i as i32) else { return };
            let (mw, mut wp) = (median_normalize(&w), vec![]);
            scan_region(&w, mw, 8, 165, 8, 312, |p, c, r| {
                let hit = if i == 0 { p[0] < 0.42 && p[1] < 0.42 && p[2] < 0.42 } else { p[0] > 1.35 * p[1] && p[0] > 1.35 * p[2] };
                if hit {
                    let q = project_to_plane(cm, c, r, 12.);
                    if (q.0 - mx).hypot(q.1 - my) < 85. { wp.push(q); }
                }
            });
            let ((gx, gy, dr), tx_, ty_) = (
                blob_pose(if wp.len() >= 15 { &wp } else { &mp[i] }, [0., 0., 1., 0., -1., 0.], 13.),
                cx + if i == 0 { -8.5 } else { 8.5 },
                cy,
            );
            let dd = (tx_ - ARM_BASES[i].0).hypot(ty_ - ARM_BASES[i].1);
            let (ux, uy) = ((tx_ - ARM_BASES[i].0) / dd, (ty_ - ARM_BASES[i].1) / dd);
            if !self.grasp(i, gx, gy, 8., 100., dr, 24., 5., HALF_PI) { return; }
            // Lift straight up at the grasp spot and let the hanging pen settle
            // BEFORE translating over the cup: a still-swinging pen carried over
            // the cup clips the pen already placed there (dominant lean failure).
            if i == 1 {
                if !self.move_ik(i, gx, gy, 230., 10., 5., 0.0, 40) { return; }
                if !self.move_ik(i, gx, gy, 230., 10., 5., 0.0, 140) { return; }
            }
            // Staged descent with a long settle at the release height so the
            // hanging pen (a ~117 mm pendulum) stops swinging before it is let
            // go -- the dominant cause of off-center landings and lean.
            for &(d, z, g, h) in &[
                (-60., 230., 5., 30), (0., 230., 5., 160), (0., 185., 5., 30),
                (0., 145., 5., 30), (0., 145., 5., 30), (0., 145., 28., 30),
                (0., 200., 28., 30), (-70., 200., 28., 30),
            ] {
                if !self.move_ik(i, tx_ + d * ux, ty_ + d * uy, z, 10., g, 0.0, h) { return; }
            }
            if !self.park_arm(i, 20) { return; }
        }
        self.move_to(3, [0.; 6], 0., 500);
    }
}

// ---------------------------------------------------------------------------
// Policy handle + C ABI
// ---------------------------------------------------------------------------

pub struct Policy {
    tx: SyncSender<Option<Vec<u8>>>,
    rx: Receiver<(i32, [f64; 14])>,
    th: Option<JoinHandle<()>>,
}

#[no_mangle]
pub extern "C" fn policy_new() -> *mut Policy {
    let (t1, r1) = sync_channel(0);
    let (t2, r2) = sync_channel(0);
    let mut controller = Controller { q: PARK_JOINTS, fast: false, perturbed: false, tx: t2, rx: r1 };
    let th = spawn(move || controller.run());
    Box::into_raw(Box::new(Policy { tx: t1, rx: r2, th: Some(th) }))
}

#[no_mangle]
pub unsafe extern "C" fn policy_free(p: *mut Policy) {
    if !p.is_null() {
        let mut o = Box::from_raw(p);
        let _ = o.tx.send(None);
        // Close the action receiver before joining: if the episode ended early
        // (timeout/exception) the policy thread may still be blocked sending an
        // action or the final "done"; dropping the receiver makes those sends
        // fail fast so the thread unwinds and join cannot deadlock.
        drop(o.rx);
        if let Some(h) = o.th.take() {
            let _ = h.join();
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn policy_step(p: *mut Policy, rgb: *const u8, out: *mut f64) -> i32 {
    let o = &mut *p;
    let msg = if rgb.is_null() { Some(vec![]) } else { Some(from_raw_parts(rgb, 230400).to_vec()) };
    if o.tx.send(msg).is_err() {
        return 4;
    }
    match o.rx.recv() {
        Ok((k, c)) => {
            if k == 3 {
                copy_nonoverlapping(c.as_ptr(), out, 14);
            }
            k
        }
        _ => 4,
    }
}
