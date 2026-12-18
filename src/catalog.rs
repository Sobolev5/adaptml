use anyhow::{ensure, Context, Result};
use candle_core::Tensor;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Entry {
    pub dtype: String,
    pub shape: Vec<usize>,
    data_offsets: [u64; 2],
    #[serde(skip)]
    shard: usize,
}

pub struct Catalog {
    pub entries: BTreeMap<String, Entry>,
    shards: Vec<(PathBuf, u64)>,
}

impl Catalog {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        let len = file.metadata()?.len();
        ensure!(
            (2..=100_000_000).contains(&size) && size <= len - 8,
            "Некорректный заголовок Safetensors"
        );
        let mut bytes = vec![0; size as usize];
        file.read_exact(&mut bytes)?;
        let mut raw: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&bytes)?;
        raw.remove("__metadata__");
        let start = size + 8;
        let entries = raw
            .into_iter()
            .map(|(key, value)| -> Result<_> {
                let item: Entry = serde_json::from_value(value)?;
                let [from, to] = item.data_offsets;
                ensure!(
                    from <= to && to <= len - start,
                    "Диапазон тензора выходит за границы файла"
                );
                Ok((key, item))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            entries,
            shards: vec![(path.to_owned(), start)],
        })
    }

    pub fn from_weights(files: &crate::weights::WeightFiles) -> Result<Self> {
        if files.routes.is_empty() {
            return Self::open(&files.shards[0]);
        }
        let mut parts = files
            .shards
            .iter()
            .map(|p| Self::open(p))
            .collect::<Result<Vec<_>>>()?;
        let mut entries = BTreeMap::new();
        for (key, &shard) in &files.routes {
            let mut entry = parts[shard]
                .entries
                .remove(key)
                .with_context(|| format!("В шарде отсутствует {key}"))?;
            entry.shard = shard;
            entries.insert(key.clone(), entry);
        }
        let shards = parts.into_iter().flat_map(|part| part.shards).collect();
        Ok(Self { entries, shards })
    }

    pub fn sample(&self, key: &str) -> Result<Vec<f32>> {
        let entry = self.entries.get(key).context("Тензор отсутствует")?;
        let (dtype, width) = match entry.dtype.as_str() {
            "F32" => (candle_core::DType::F32, 4),
            "BF16" => (candle_core::DType::BF16, 2),
            "F16" => (candle_core::DType::F16, 2),
            "F64" => (candle_core::DType::F64, 8),
            "I64" => (candle_core::DType::I64, 8),
            "U32" => (candle_core::DType::U32, 4),
            "U8" | "BOOL" => (candle_core::DType::U8, 1),
            _ => anyhow::bail!(
                "Тип {} доступен в каталоге, числовой предпросмотр не реализован",
                entry.dtype
            ),
        };
        let [from, to] = entry.data_offsets;
        ensure!((to - from) % width == 0, "Некорректный размер тензора");
        let count = ((to - from) / width).min(512) as usize;
        let mut bytes = vec![0; count * width as usize];
        let (path, start) = &self.shards[entry.shard];
        let mut file = File::open(path)?;
        file.seek(SeekFrom::Start(start + from))?;
        file.read_exact(&mut bytes)?;
        Ok(
            Tensor::from_raw_buffer(&bytes, dtype, &[count], &candle_core::Device::Cpu)?
                .to_dtype(candle_core::DType::F32)?
                .to_vec1()?,
        )
    }
}
