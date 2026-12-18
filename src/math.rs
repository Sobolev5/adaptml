use nalgebra::{DMatrix, SymmetricEigen};

pub fn distance(a: &[f32], b: &[f32]) -> (f32, f32) {
    let (mut aa, mut bb, mut ab, mut delta) = (0.0_f64, 0.0, 0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) {
        let (a, b) = (f64::from(a), f64::from(b));
        aa += a * a;
        bb += b * b;
        ab += a * b;
        delta += (a - b) * (a - b);
    }
    let denominator = (aa * bb).sqrt();
    let cosine = if denominator > 0.0 {
        (ab / denominator).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    (cosine as f32, delta.sqrt() as f32)
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct PcaBasis {
    pub center: Vec<f64>,
    pub axes: [Vec<f64>; 3],
    pub explained: [f64; 3],
    pub observations: usize,
}

impl PcaBasis {
    pub fn fit(rows: &[&[f32]]) -> Option<Self> {
        if rows.len() < 2
            || rows[0].is_empty()
            || rows
                .iter()
                .any(|r| r.len() != rows[0].len() || r.iter().any(|x| !x.is_finite()))
        {
            return None;
        }
        let n = rows.len();
        let dim = rows[0].len();
        let mut means = vec![0.0; dim];
        for row in rows {
            for (sum, &x) in means.iter_mut().zip(*row) {
                *sum += f64::from(x);
            }
        }
        means.iter_mut().for_each(|v| *v /= n as f64);
        let centered = DMatrix::from_fn(n, dim, |r, c| f64::from(rows[r][c]) - means[c]);
        let gram = &centered * centered.transpose();
        let eigen = SymmetricEigen::new(gram);
        let mut order: Vec<_> = (0..n).collect();
        order.sort_by(|&a, &b| eigen.eigenvalues[b].total_cmp(&eigen.eigenvalues[a]));
        let sum = eigen.eigenvalues.iter().map(|x| x.max(0.0)).sum::<f64>();
        let mut explained = [0.0; 3];
        let axes = std::array::from_fn(|axis| {
            if let Some(&i) = order.get(axis) {
                let value = eigen.eigenvalues[i].max(0.0);
                if value > 1e-10 && sum > 0.0 {
                    explained[axis] = value / sum;
                    let column = eigen.eigenvectors.column(i);
                    let pivot = column
                        .iter()
                        .copied()
                        .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                        .unwrap_or(1.0);
                    let component = centered.transpose() * column;
                    return component
                        .iter()
                        .map(|v| v * pivot.signum() / value.sqrt())
                        .collect();
                }
            }
            vec![0.0; dim]
        });
        Some(Self {
            center: means,
            axes,
            explained,
            observations: n,
        })
    }
    pub fn transform(&self, rows: &[&[f32]]) -> Vec<[f32; 3]> {
        rows.iter()
            .map(|r| {
                std::array::from_fn(|axis| {
                    self.axes[axis]
                        .iter()
                        .zip(self.center.iter().zip(*r))
                        .map(|(component, (center, value))| {
                            component * (f64::from(*value) - center)
                        })
                        .sum::<f64>() as f32
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pca_retains_distance_for_rank_one_data() {
        let rows: Vec<&[f32]> = vec![&[1., 2., 3.], &[2., 4., 6.], &[3., 6., 9.]];
        let basis = PcaBasis::fit(&rows).unwrap();
        let coords = basis.transform(&rows);
        let x = coords[0][0] - coords[2][0];
        assert!((x.abs() - distance(rows[0], rows[2]).1).abs() < 1e-5);
        assert!(coords.iter().all(|p| p[1].abs() < 1e-5));
        assert!((basis.explained[0] - 1.).abs() < 1e-8);
    }
}
