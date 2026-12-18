use crate::{
    engine::{Run, Trajectory},
    knowledge::{self, Knowledge},
    math::PcaBasis,
};
use anyhow::{ensure, Context, Result};
use safetensors::{
    tensor::{serialize_to_file, Dtype, TensorView},
    SafeTensors,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

mod aml;

pub type Runs = [Option<Box<Run>>; 2];
pub const ARCHIVE_LIMIT: usize = 12;
const FILE_LIMIT: u64 = 256 * 1024 * 1024;

#[derive(Clone)]
pub struct Branch {
    pub id: u32,
    pub parent: Option<u32>,
    pub name: String,
    pub run: Box<Run>,
}

#[derive(Deserialize, Serialize)]
struct BranchRecord {
    id: u32,
    parent: Option<u32>,
    name: String,
    run: Value,
}

#[derive(Deserialize, Serialize)]
struct Manifest {
    version: u32,
    runs: [Option<Value>; 2],
    basis: Option<PcaBasis>,
    baseline_basis: bool,
    prompt: String,
    #[serde(default)]
    branches: Vec<BranchRecord>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    knowledge: BTreeMap<String, String>,
}

pub struct Workspace {
    pub runs: Runs,
    pub basis: Option<PcaBasis>,
    pub baseline_basis: bool,
    pub prompt: String,
    pub branches: Vec<Branch>,
    pub knowledge: Option<Knowledge>,
}

struct Blob {
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

impl Blob {
    fn frames<'a>(
        frames: impl ExactSizeIterator<Item = &'a Trajectory>,
        layers: usize,
        width: usize,
    ) -> Result<Self> {
        let count = frames.len();
        let mut bytes = Vec::new();
        for frame in frames {
            ensure!(
                frame.len() == layers && frame.iter().all(|r| r.len() == width),
                "Разная размерность в трассе"
            );
            bytes.extend(frame.iter().flatten().flat_map(|x| x.to_le_bytes()));
        }
        Ok(Self {
            shape: vec![count, layers, width],
            bytes,
        })
    }
}

fn tensor_bytes(run: &Run) -> usize {
    fn words(rows: &Trajectory) -> usize {
        rows.iter().map(Vec::len).sum()
    }
    let frames = run.prompt_layers.iter().flatten().map(words).sum::<usize>();
    let steps = run
        .steps
        .iter()
        .map(|step| words(&step.layers))
        .sum::<usize>();
    (frames + steps + run.applied_shift.as_ref().map_or(0, Vec::len)) * size_of::<f32>()
}

pub fn check_archive(branches: &[Branch], additional: &Run) -> Result<()> {
    ensure!(
        branches.len() < ARCHIVE_LIMIT,
        "Архив содержит максимум {ARCHIVE_LIMIT} веток"
    );
    let bytes =
        branches.iter().map(|b| tensor_bytes(&b.run)).sum::<usize>() + tensor_bytes(additional);
    ensure!(
        bytes <= 128 * 1024 * 1024,
        "Архив превысит 128 МБ. Сохраните текущий workspace и откройте новый"
    );
    Ok(())
}

pub fn save(
    path: &Path,
    runs: &Runs,
    basis: Option<&PcaBasis>,
    baseline_basis: bool,
    prompt: &str,
) -> Result<()> {
    save_archive(path, runs, basis, baseline_basis, prompt, &[])
}

pub fn save_archive(
    path: &Path,
    runs: &Runs,
    basis: Option<&PcaBasis>,
    baseline_basis: bool,
    prompt: &str,
    branches: &[Branch],
) -> Result<()> {
    save_project(path, runs, basis, baseline_basis, prompt, branches, None)
}

pub fn save_project(
    path: &Path,
    runs: &Runs,
    basis: Option<&PcaBasis>,
    baseline_basis: bool,
    prompt: &str,
    branches: &[Branch],
    project: Option<&Knowledge>,
) -> Result<()> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("aml"))
    {
        return aml::save(path, project, |workspace| {
            save_legacy(
                workspace,
                runs,
                basis,
                baseline_basis,
                prompt,
                branches,
                None,
            )
        });
    }
    save_legacy(path, runs, basis, baseline_basis, prompt, branches, project)
}

fn save_legacy(
    path: &Path,
    runs: &Runs,
    basis: Option<&PcaBasis>,
    baseline_basis: bool,
    prompt: &str,
    branches: &[Branch],
    project: Option<&Knowledge>,
) -> Result<()> {
    let count = runs
        .iter()
        .flatten()
        .map(|run| tensor_bytes(run))
        .sum::<usize>()
        + branches.iter().map(|b| tensor_bytes(&b.run)).sum::<usize>();
    ensure!(
        count as u64 <= FILE_LIMIT - 16 * 1024 * 1024,
        "Файл рабочего пространства превысит 256 МБ"
    );
    let mut blobs = BTreeMap::new();
    let mut record = [None, None];
    for (slot, run) in runs.iter().enumerate() {
        if let Some(run) = run {
            record[slot] = Some(encode_run(&slot.to_string(), run, &mut blobs)?);
        }
    }
    let archived = branches
        .iter()
        .map(|branch| {
            Ok(BranchRecord {
                id: branch.id,
                parent: branch.parent,
                name: branch.name.clone(),
                run: encode_run(&format!("branch.{}", branch.id), &branch.run, &mut blobs)?,
            })
        })
        .collect::<Result<_>>()?;
    let mut payload = BTreeMap::<String, Vec<u8>>::new();
    if let Some(project) = project {
        project.validate()?;
        payload.insert(
            "knowledge.manifest".to_owned(),
            serde_json::to_vec(project)?,
        );
        for doc in &project.documents {
            payload.insert(
                format!("knowledge.doc.{}", doc.sha256),
                doc.original.clone(),
            );
        }
        if let Some(adapter) = &project.adapter {
            payload.insert("knowledge.adapter".into(), adapter.bytes()?);
        }
        for (kind, task) in &project.workflows.tasks {
            if let Some(adapter) = &task.adapter {
                payload.insert(
                    format!("knowledge.workflow.{kind}.adapter"),
                    adapter.bytes()?,
                );
            }
        }
        ensure!(
            count.saturating_add(payload.values().map(Vec::len).sum::<usize>()) as u64
                <= FILE_LIMIT - 16 * 1024 * 1024,
            "Файл рабочего пространства превысит 256 МБ"
        );
    }
    let manifest = Manifest {
        version: if project.is_some() { 3 } else { 2 },
        runs: record,
        basis: basis.cloned(),
        baseline_basis,
        prompt: prompt.to_owned(),
        branches: archived,
        knowledge: payload
            .iter()
            .map(|(key, bytes)| (key.clone(), knowledge::digest(bytes)))
            .collect(),
    };
    let metadata = Some(std::collections::HashMap::from([(
        "adaptml".to_owned(),
        serde_json::to_string(&manifest)?,
    )]));
    let mapped = blobs
        .iter()
        .map(|(name, blob)| {
            Ok((
                name.as_str(),
                TensorView::new(Dtype::F32, blob.shape.clone(), &blob.bytes)?,
            ))
        })
        .chain(payload.iter().map(|(key, bytes)| {
            Ok((
                key.as_str(),
                TensorView::new(Dtype::U8, vec![bytes.len()], bytes)?,
            ))
        }))
        .collect::<Result<Vec<_>>>()?;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let temporary = tempfile::NamedTempFile::new_in(dir)?.into_temp_path();
    serialize_to_file(mapped, &metadata, &temporary)?;
    temporary.persist(path).map_err(|e| e.error)?;
    Ok(())
}

fn encode_run(prefix: &str, run: &Run, blobs: &mut BTreeMap<String, Blob>) -> Result<Value> {
    let shape_source = run
        .steps
        .first()
        .map(|s| &s.layers)
        .or_else(|| run.prompt_layers.as_ref()?.first());
    if let Some(t) = shape_source {
        let width = t.first().context("У активаций отсутствует ширина")?.len();
        let layers = t.len();
        if let Some(frames) = run.prompt_layers.as_ref() {
            blobs.insert(
                format!("{prefix}.prompt"),
                Blob::frames(frames.iter(), layers, width)?,
            );
        }
        blobs.insert(
            format!("{prefix}.steps"),
            Blob::frames(run.steps.iter().map(|s| &s.layers), layers, width)?,
        );
    }
    if let Some(vector) = &run.applied_shift {
        blobs.insert(
            format!("{prefix}.shift"),
            Blob {
                shape: vec![vector.len()],
                bytes: vector.iter().flat_map(|x| x.to_le_bytes()).collect(),
            },
        );
    }
    let steps: Vec<_> = run.steps.iter().map(|s| json!({
        "id":s.id,"piece":s.piece,"context_position":s.context_position,"entropy":s.entropy,
        "margin":s.margin,"choices":s.choices,"sampling_probability":s.sampling_probability,"layers":[]
    })).collect();
    Ok(json!({
        "prompt":run.prompt,"input_tokens":run.input_tokens,"prompt_layers":null,
        "text":run.text,"stop":run.stop,"steps":steps,"weights_sha256":run.weights_sha256,
        "tokenizer_sha256":run.tokenizer_sha256,"engine":run.engine,"settings":run.settings,
        "applied_shift":null,"edits":run.edits,"first_token_ms":run.first_token_ms,"elapsed_ms":run.elapsed_ms
        ,"layer_profile":run.layer_profile,"adapter_sha256":run.adapter_sha256
    }))
}

pub fn load(path: &Path, layers: usize, width: usize) -> Result<Workspace> {
    ensure!(
        path.metadata()?.len() <= FILE_LIMIT,
        "Рабочее пространство превышает 256 МБ"
    );
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut signature = [0; 4];
    file.read_exact(&mut signature)?;
    if signature == *b"PK\x03\x04"
        || path
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("aml"))
    {
        return aml::load(file, layers, width);
    }
    let mut bytes = signature.to_vec();
    file.take(FILE_LIMIT - 3).read_to_end(&mut bytes)?;
    load_inner(&bytes, layers, width)
}

fn load_inner(bytes: &[u8], layers: usize, width: usize) -> Result<Workspace> {
    ensure!(
        layers > 0
            && width > 0
            && layers
                .checked_mul(width)
                .is_some_and(|size| size <= 1_000_000),
        "Некорректная геометрия workspace"
    );
    ensure!(
        bytes.len() as u64 <= FILE_LIMIT,
        "Рабочее пространство превышает 256 МБ"
    );
    let (_, header) = SafeTensors::read_metadata(bytes)?;
    let entry = header
        .metadata()
        .as_ref()
        .and_then(|m| m.get("adaptml"))
        .context("Это не рабочее пространство AdaptML")?;
    let manifest: Manifest = serde_json::from_str(entry)?;
    ensure!(
        (1..=3).contains(&manifest.version),
        "Неподдерживаемая версия рабочего пространства"
    );
    ensure!(
        manifest.branches.len() <= ARCHIVE_LIMIT,
        "Слишком много сохранённых веток"
    );
    let tensors = SafeTensors::deserialize(bytes)?;
    let knowledge = if manifest.version == 3 {
        ensure!(
            (1..=29).contains(&manifest.knowledge.len()),
            "Неверный список артефактов Knowledge"
        );
        let read = |key: &str, limit: usize| -> Result<&[u8]> {
            let expected = manifest
                .knowledge
                .get(key)
                .with_context(|| format!("В манифесте нет {key}"))?;
            let tensor = tensors.tensor(key)?;
            let data = tensor.data();
            ensure!(
                tensor.dtype() == Dtype::U8
                    && tensor.shape() == [data.len()]
                    && data.len() <= limit
                    && knowledge::digest(data) == *expected,
                "Артефакт {key} повреждён или превышает ограничение"
            );
            Ok(data)
        };
        let mut project: Knowledge =
            serde_json::from_slice(read("knowledge.manifest", 8 * 1024 * 1024)?)?;
        ensure!(project.documents.len() <= 24, "Слишком много документов");
        for doc in &mut project.documents {
            ensure!(
                doc.sha256.len() == 64 && doc.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
                "Неверный SHA-256 документа"
            );
            doc.original = read(
                &format!("knowledge.doc.{}", doc.sha256),
                knowledge::MAX_DOCUMENT,
            )?
            .to_vec();
        }
        if manifest.knowledge.contains_key("knowledge.adapter") {
            project.adapter = Some(crate::training::Adapter::from_bytes(read(
                "knowledge.adapter",
                24 * 1024 * 1024,
            )?)?);
        }
        for (kind, task) in &mut project.workflows.tasks {
            let key = format!("knowledge.workflow.{kind}.adapter");
            if manifest.knowledge.contains_key(&key) {
                task.adapter = Some(crate::training::Adapter::from_bytes(read(
                    &key,
                    24 * 1024 * 1024,
                )?)?);
            }
        }
        ensure!(
            manifest.knowledge.len()
                == 1 + project.documents.len()
                    + usize::from(project.adapter.is_some())
                    + project
                        .workflows
                        .tasks
                        .values()
                        .filter(|t| t.adapter.is_some())
                        .count(),
            "Лишний вложенный артефакт"
        );
        project.validate()?;
        project.workflows.migrate(project.tool_studio.as_ref());
        Some(project)
    } else {
        None
    };
    let mut runs = [None, None];
    for (slot, record) in manifest.runs.into_iter().enumerate() {
        if let Some(data) = record {
            runs[slot] = Some(Box::new(decode_run(
                &slot.to_string(),
                data,
                &tensors,
                layers,
                width,
            )?));
        }
    }
    let mut ids = BTreeSet::new();
    let mut branches = Vec::new();
    for b in manifest.branches {
        ensure!(
            b.id > 0
                && !ids.contains(&b.id)
                && b.parent.is_none_or(|id| ids.contains(&id))
                && !b.name.trim().is_empty()
                && b.name.len() <= 96,
            "Некорректная история веток"
        );
        let run = decode_run(&format!("branch.{}", b.id), b.run, &tensors, layers, width)?;
        ids.insert(b.id);
        branches.push(Branch {
            id: b.id,
            parent: b.parent,
            name: b.name,
            run: Box::new(run),
        });
    }
    if let Some(b) = manifest.basis.as_ref() {
        ensure!(
            b.center.len() == width
                && b.center.iter().all(|v| v.is_finite())
                && b.axes
                    .iter()
                    .all(|a| a.len() == width && a.iter().all(|v| v.is_finite())),
            "Неправильная база PCA"
        );
    }
    Ok(Workspace {
        runs,
        basis: manifest.basis,
        baseline_basis: manifest.baseline_basis,
        prompt: manifest.prompt,
        branches,
        knowledge,
    })
}

fn decode_run(
    prefix: &str,
    data: Value,
    tensors: &SafeTensors<'_>,
    layers: usize,
    width: usize,
) -> Result<Run> {
    let read_frames = |key: &str, count: usize| -> Result<Vec<Trajectory>> {
        let tensor = tensors.tensor(key)?;
        ensure!(
            tensor.dtype() == Dtype::F32 && tensor.shape() == [count, layers, width],
            "Неверная размерность {key}"
        );
        tensor
            .data()
            .chunks_exact(layers * width * 4)
            .map(|frame| frame.chunks_exact(width * 4).map(read_f32).collect())
            .collect()
    };
    let mut run: Run = serde_json::from_value(data)?;
    ensure!(
        run.input_tokens.len() <= 512 && run.steps.len() <= 128,
        "Трасса превышает бюджет токенов"
    );
    if !run.steps.is_empty() {
        let frames = read_frames(&format!("{prefix}.steps"), run.steps.len())?;
        for (step, trace) in run.steps.iter_mut().zip(frames) {
            step.layers = trace;
        }
    }
    let key = format!("{prefix}.prompt");
    if tensors.tensor(&key).is_ok() {
        run.prompt_layers = Some(read_frames(&key, run.input_tokens.len())?);
    }
    if let Ok(tensor) = tensors.tensor(&format!("{prefix}.shift")) {
        ensure!(
            tensor.dtype() == Dtype::F32 && tensor.shape() == [width],
            "Неверная размерность steering"
        );
        run.applied_shift = Some(read_f32(tensor.data())?);
    }
    Ok(run)
}

fn read_f32(data: &[u8]) -> Result<Vec<f32>> {
    data.chunks_exact(4)
        .map(|p| {
            let v = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            ensure!(
                v.is_finite(),
                "В рабочем пространстве есть NaN или Infinity"
            );
            Ok(v)
        })
        .collect()
}
