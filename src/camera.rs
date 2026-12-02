//! 6-DOF camera: double-precision universe position plus a quaternion
//! orientation. Rotations are applied in the camera's local frame, so there
//! is no gimbal lock and no fixed "world up".

use crate::seed::UniversePos;

pub type V3 = [f64; 3];

pub fn add(a: V3, b: V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
pub fn sub(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
pub fn mul(a: V3, s: f64) -> V3 {
    [a[0] * s, a[1] * s, a[2] * s]
}
pub fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
pub fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
pub fn len(a: V3) -> f64 {
    dot(a, a).sqrt()
}
pub fn norm(a: V3) -> V3 {
    let l = len(a);
    if l > 0.0 {
        mul(a, 1.0 / l)
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Quat {
    pub w: f64,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Quat {
    pub const IDENTITY: Quat = Quat { w: 1.0, x: 0.0, y: 0.0, z: 0.0 };

    pub fn axis_angle(axis: V3, angle: f64) -> Quat {
        let a = norm(axis);
        let (s, c) = (angle * 0.5).sin_cos();
        Quat { w: c, x: a[0] * s, y: a[1] * s, z: a[2] * s }
    }

    pub fn mul(self, o: Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    pub fn normalized(self) -> Quat {
        let l = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        Quat { w: self.w / l, x: self.x / l, y: self.y / l, z: self.z / l }
    }

    pub fn rotate(self, v: V3) -> V3 {
        let q = [self.x, self.y, self.z];
        let t = mul(cross(q, v), 2.0);
        add(add(v, mul(t, self.w)), cross(q, t))
    }

    /// Orientation whose forward (-Z) is `fwd` and whose up is close to `up`.
    pub fn look(fwd: V3, up: V3) -> Quat {
        let f = norm(fwd);
        let r = norm(cross(f, up));
        let u = cross(r, f);
        let b = mul(f, -1.0);
        // Rotation matrix columns: r, u, b.
        let (m00, m11, m22) = (r[0], u[1], b[2]);
        let trace = m00 + m11 + m22;
        let q = if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            Quat { w: 0.25 * s, x: (u[2] - b[1]) / s, y: (b[0] - r[2]) / s, z: (r[1] - u[0]) / s }
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Quat { w: (u[2] - b[1]) / s, x: 0.25 * s, y: (u[0] + r[1]) / s, z: (b[0] + r[2]) / s }
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Quat { w: (b[0] - r[2]) / s, x: (u[0] + r[1]) / s, y: 0.25 * s, z: (b[1] + u[2]) / s }
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Quat { w: (r[1] - u[0]) / s, x: (b[0] + r[2]) / s, y: (b[1] + u[2]) / s, z: 0.25 * s }
        };
        q.normalized()
    }
}

pub struct Camera {
    pub pos: UniversePos,
    pub orient: Quat,
    pub vel: V3,
    pub roll_vel: f64,
    pub fov_y: f64,
}

impl Camera {
    pub fn new(pos: UniversePos, orient: Quat) -> Self {
        Camera { pos, orient, vel: [0.0; 3], roll_vel: 0.0, fov_y: 70f64.to_radians() }
    }

    pub fn right(&self) -> V3 {
        self.orient.rotate([1.0, 0.0, 0.0])
    }
    pub fn up(&self) -> V3 {
        self.orient.rotate([0.0, 1.0, 0.0])
    }
    pub fn forward(&self) -> V3 {
        self.orient.rotate([0.0, 0.0, -1.0])
    }

    /// Rotate about the camera's own axes.
    pub fn rotate_local(&mut self, yaw: f64, pitch: f64, roll: f64) {
        let q = Quat::axis_angle([0.0, 1.0, 0.0], yaw)
            .mul(Quat::axis_angle([1.0, 0.0, 0.0], pitch))
            .mul(Quat::axis_angle([0.0, 0.0, -1.0], roll));
        self.orient = self.orient.mul(q).normalized();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn look_produces_requested_basis() {
        for (f, u) in [([0.3, -0.2, 0.9], [0.0, 1.0, 0.0]), ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]), ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])] {
            let q = Quat::look(f, u);
            let fwd = q.rotate([0.0, 0.0, -1.0]);
            let nf = norm(f);
            assert!(len(sub(fwd, nf)) < 1e-9, "{fwd:?} vs {nf:?}");
            assert!(dot(q.rotate([0.0, 1.0, 0.0]), u) > 0.0);
        }
    }
}
