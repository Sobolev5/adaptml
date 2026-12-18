use anyhow::{ensure, Context, Result};
use candle_core::safetensors::BufferedSafetensors;
use candle_core::{DType, Device, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init, VarBuilder};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Component, Path, PathBuf};

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

pub struct WeightFiles {
    pub source: PathBuf,
    pub shards: Vec<PathBuf>,
    pub routes: BTreeMap<String, usize>,
    indexed: bool,
}

impl WeightFiles {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let single = dir.join("model.safetensors");
        if single.is_file() {
            return Ok(Self {
                source: single.clone(),
                shards: vec![single],
                routes: BTreeMap::new(),
                indexed: false,
            });
        }
        let source = dir.join("model.safetensors.index.json");
        ensure!(
            source
                .metadata()
                .context("Укажите папку с весами Safetensors")?
                .len()
                <= 16 * 1024 * 1024,
            "Индекс весов слишком велик"
        );
        let index: Index = serde_json::from_slice(&std::fs::read(&source)?)?;
        ensure!(
            !index.weight_map.is_empty(),
            "В индексе отсутствуют тензоры"
        );
        let names: BTreeSet<_> = index.weight_map.values().cloned().collect();
        ensure!(names.len() <= 512, "Слишком много частей модели");
        let mut shards = Vec::new();
        let mut ids = BTreeMap::new();
        let canonical_dir = dir.canonicalize()?;
        for name in names {
            let path = Path::new(&name);
            ensure!(
                matches!(
                    path.components().collect::<Vec<_>>().as_slice(),
                    [Component::Normal(_)]
                ) && path.extension().is_some_and(|ext| ext == "safetensors")
                    && !name.contains(':'),
                "Небезопасный путь к шарду: {name}"
            );
            let path = dir
                .join(path)
                .canonicalize()
                .with_context(|| format!("Открытие части {name}"))?;
            ensure!(
                path.parent() == Some(&canonical_dir) && path.is_file(),
                "Часть модели находится вне папки: {name}"
            );
            ids.insert(name, shards.len());
            shards.push(path);
        }
        let routes = index
            .weight_map
            .into_iter()
            .map(|(key, name)| (key, ids[&name]))
            .collect();
        Ok(Self {
            source,
            shards,
            routes,
            indexed: true,
        })
    }

    pub fn load(&self, device: &Device) -> Result<(VarBuilder<'static>, String)> {
        let mut digest = Sha256::new();
        if self.indexed {
            digest.update(b"adaptml-hf-shards-v1\0");
            for (tensor, index) in &self.routes {
                digest.update((tensor.len() as u64).to_le_bytes());
                digest.update(tensor.as_bytes());
                digest.update((*index as u64).to_le_bytes());
            }
        }
        let mut shards = Vec::new();
        for path in &self.shards {
            let bytes =
                std::fs::read(path).with_context(|| format!("Чтение {}", path.display()))?;
            if self.indexed {
                digest.update((bytes.len() as u64).to_le_bytes());
            }
            digest.update(&bytes);
            shards.push(BufferedSafetensors::new(bytes)?);
        }
        for (tensor, &index) in &self.routes {
            shards[index]
                .get(tensor)
                .with_context(|| format!("Тензор {tensor} отсутствует в части из индекса"))?;
        }
        let builder = VarBuilder::from_backend(
            Box::new(Shards {
                routes: self.routes.clone(),
                shards,
            }),
            DType::F32,
            device.clone(),
        );
        Ok((builder, format!("{:x}", digest.finalize())))
    }
}

struct Shards {
    routes: BTreeMap<String, usize>,
    shards: Vec<BufferedSafetensors>,
}

impl SimpleBackend for Shards {
    fn get(
        &self,
        shape: Shape,
        name: &str,
        hint: Init,
        dtype: DType,
        device: &Device,
    ) -> candle_core::Result<Tensor> {
        let index = if self.routes.is_empty() {
            Some(0)
        } else {
            self.routes.get(name).copied()
        };
        let index = index.ok_or_else(|| candle_core::Error::CannotFindTensor {
            path: name.to_owned(),
        })?;
        SimpleBackend::get(&self.shards[index], shape, name, hint, dtype, device)
    }

    fn contains_tensor(&self, name: &str) -> bool {
        if self.routes.is_empty() {
            self.shards[0].get(name).is_ok()
        } else {
            self.routes.contains_key(name)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::tensor::{serialize_to_file, Dtype, TensorView};

    #[test]
    fn index_routes_tensor_names_to_the_correct_shard() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for (name, tensor, value) in [
            ("a.safetensors", "one", 4.0_f32),
            ("b.safetensors", "two", 7.0_f32),
        ] {
            let bytes = value.to_le_bytes();
            let view = TensorView::new(Dtype::F32, vec![1], &bytes)?;
            serialize_to_file([(tensor, view)], &None, &dir.path().join(name))?;
        }
        let index = dir.path().join("model.safetensors.index.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"one":"a.safetensors","two":"b.safetensors"}}"#,
        )?;
        let files = WeightFiles::from_dir(dir.path())?;
        let (weights, hash) = files.load(&Device::Cpu)?;
        let catalog = crate::catalog::Catalog::from_weights(&files)?;
        assert_eq!(catalog.sample("one")?, [4.0]);
        assert_eq!(weights.get(1, "two")?.to_vec1::<f32>()?, [7.0]);
        assert_eq!(hash.len(), 64);
        std::fs::write(index, r#"{"weight_map":{"one":"../a.safetensors"}}"#)?;
        assert!(WeightFiles::from_dir(dir.path()).is_err());
        Ok(())
    }
}
