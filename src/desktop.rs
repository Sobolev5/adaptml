use adaptml::catalog::Catalog;
use adaptml::debugger::{Controller, Stage};
use adaptml::engine::{self, LensRow, Run, Settings, Trajectory, BUILTINS};
use adaptml::home;
use adaptml::knowledge::{evaluation, Dataset, Knowledge, ModelIdentity, RetrievalConfig, Split};
use adaptml::prefs::{Layout, Preferences};
use adaptml::training::{Adapter, TrainConfig};
use adaptml::workspace::{self, Branch};
use adaptml::{
    math, qwen,
    worker::{self, Command, Event as WorkerEvent},
};
use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use tao::{
    dpi::LogicalSize,
    event::{Event, WindowEvent},
    event_loop::{ControlFlow, EventLoopBuilder},
    window::{Window, WindowBuilder},
};
#[cfg(windows)]
use wry::WebViewBuilderExtWindows;
use wry::{WebView, WebViewBuilder};

const VERSION: &str = env!("CARGO_PKG_VERSION");
type Runs = [Option<Box<Run>>; 2];

enum Signal {
    Action(String),
    Worker(WorkerEvent),
    Backup(Result<()>),
    DatasetPage(Value),
}

#[derive(Clone, Copy, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum Position {
    Input { index: usize },
    Decode { index: usize },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum Action {
    Init,
    UiLanguage {
        language: String,
    },
    PythonWorkflow {
        operation: String,
        settings: Value,
        #[serde(default)]
        project_name: String,
        #[serde(default)]
        source: String,
        #[serde(default)]
        check_source: String,
    },
    PythonPath {
        field: String,
        current: Option<PathBuf>,
    },
    ExampleDataset {
        path: PathBuf,
    },
    AdapterOperation {
        settings: Value,
        options: Value,
    },
    AdapterReceipt {
        model: PathBuf,
        output: PathBuf,
        task: String,
    },
    DatasetPreview {
        path: PathBuf,
        task: String,
        id: u64,
        page: usize,
        query: String,
    },
    DatasetSplit {
        path: PathBuf,
        task: String,
        options: Value,
        id: u64,
    },
    BenchmarkSample {
        path: PathBuf,
        index: usize,
        question: String,
        answer: String,
        infer: bool,
    },
    ExportDataset {
        path: PathBuf,
        task: String,
    },
    SaveTrainingLog {
        text: String,
    },
    ToolStudio {
        operation: String,
        #[serde(default)]
        data: Value,
    },
    Workflow {
        operation: String,
        #[serde(default)]
        data: Value,
    },
    BrowseStartupProject,
    SelectStartupProject {
        path: PathBuf,
    },
    ClearStartupProject,
    SaveLayout {
        layout: Layout,
    },
    Draft {
        prompt: String,
    },
    OpenRecent {
        index: usize,
    },
    Recover,
    RestoreDraft,
    Window {
        action: String,
    },
    Tokenize {
        prompt: String,
        formatted: bool,
    },
    Run {
        slot: usize,
        prompt: String,
        settings: Settings,
        #[serde(default)]
        debug: bool,
    },
    Debug {
        command: String,
    },
    Breakpoint {
        layer: usize,
        #[serde(default)]
        before: bool,
        condition: Option<String>,
    },
    RunToLayer {
        layer: usize,
    },
    DebugEdit {
        coordinate: usize,
        value: f32,
    },
    Choose {
        slot: usize,
        position: Position,
    },
    SelectInput {
        prompt: String,
        formatted: bool,
        index: usize,
        start: usize,
        end: usize,
    },
    Layer {
        index: usize,
    },
    Projection {
        baseline: bool,
    },
    Lens,
    Attention,
    FirstDifference,
    FocusRun {
        slot: usize,
    },
    Replay,
    Patch {
        settings: Settings,
        alpha: f32,
    },
    ForcedComparison {
        settings: Settings,
    },
    Example,
    Cancel,
    OpenModel,
    BrowseStartupModel,
    SelectLocalModel {
        path: PathBuf,
    },
    RefreshLocalModels,
    DownloadModel {
        repo: String,
    },
    SelectDevice {
        device: String,
    },
    OpenSmallModel,
    OpenWeights,
    ReadTensor {
        key: String,
    },
    OpenPrompt,
    SavePrompt {
        prompt: String,
    },
    OpenRuns,
    SaveRuns {
        #[serde(default)]
        current: bool,
        prompt: String,
    },
    NewWorkspace {
        name: String,
    },
    Fork {
        name: String,
    },
    Checkout {
        id: u32,
    },
    ExportVector,
    Fit {
        name: String,
        layer: usize,
        plus: Vec<String>,
        minus: Vec<String>,
    },
    Fix {
        name: String,
        layer: usize,
        good: String,
        settings: Settings,
    },
    Scan {
        text: String,
        layer: usize,
    },
    PreviewScript {
        text: String,
    },
    ExecuteScript {
        text: String,
    },
    OpenScript,
    ExportScript,
    KnowledgeOpen,
    KnowledgeNew,
    KnowledgeTemplate,
    RoutingTemplate,
    VacuumTemplate,
    OpenQwenModel,
    HomeTemplate,
    HomePreview {
        text: String,
    },
    HomeExecute,
    HomeReset,
    KnowledgeGoal {
        name: String,
        goal: String,
    },
    KnowledgeImport,
    KnowledgePage {
        sha256: String,
        page: u32,
    },
    KnowledgeOriginal {
        sha256: String,
    },
    KnowledgeDataset,
    KnowledgeImportDataset,
    KnowledgeSetDataset {
        text: String,
    },
    KnowledgeExportDataset,
    KnowledgeRetrieval {
        settings: RetrievalConfig,
    },
    KnowledgeIndex,
    KnowledgeCompare {
        question: String,
        mode: evaluation::Mode,
    },
    KnowledgeInspect,
    KnowledgeEvaluate {
        split: Split,
    },
    KnowledgeTrain {
        config: TrainConfig,
    },
    KnowledgeImportAdapter,
    KnowledgeExportAdapter,
    KnowledgeExportGguf,
    KnowledgeExport,
}

struct State {
    tx: mpsc::Sender<Command>,
    cancel: Arc<AtomicBool>,
    controller: Arc<Controller>,
    breakpoints: BTreeMap<(usize, Stage), String>,
    model_dir: PathBuf,
    weight_file: PathBuf,
    catalog: Option<Catalog>,
    config: Option<qwen::Config>,
    loaded: bool,
    identity: Option<(String, String)>,
    busy: bool,
    startup_project: Option<PathBuf>,
    pending_example: Option<Value>,
    python_project_file: Option<PathBuf>,
    workspace_file: Option<PathBuf>,
    pending_model: Option<PathBuf>,
    external: bool,
    selected_device: String,
    available_devices: Vec<String>,
    runs: Runs,
    branches: Vec<Branch>,
    branch_origin: [Option<u32>; 2],
    pending_branch: Option<u32>,
    lens: [Vec<LensRow>; 2],
    focus: usize,
    position: Position,
    layer: usize,
    basis: Option<math::PcaBasis>,
    baseline_basis: bool,
    pending_fix: Option<(String, Settings)>,
    knowledge: Option<Knowledge>,
    pending_pair: Option<evaluation::Pair>,
    knowledge_index: Option<usize>,
    home_pending: Option<home::Call>,
    tool_session: Option<adaptml::tool_studio::Session>,
    tool_import: Option<Vec<adaptml::tool_studio::Tool>>,
    workflow_runs: BTreeMap<String, Box<Run>>,
    script_report: Option<adaptml::script::Report>,
    prefs: Option<Preferences>,
    latest_prompt: Option<String>,
    formatted_tokens: bool,
    preview_cancel: Arc<AtomicBool>,
    backup_active: bool,
    backup_again: bool,
    event_proxy: tao::event_loop::EventLoopProxy<Signal>,
}

impl State {
    fn new(
        tx: mpsc::Sender<Command>,
        cancel: Arc<AtomicBool>,
        controller: Arc<Controller>,
        event_proxy: tao::event_loop::EventLoopProxy<Signal>,
    ) -> Self {
        let model_dir = crate::model_dir();
        Self {
            tx,
            cancel,
            controller,
            breakpoints: BTreeMap::from([((14, Stage::Output), String::new())]),
            weight_file: model_dir.join("model.safetensors"),
            model_dir,
            config: None,
            catalog: None,
            loaded: false,
            identity: None,
            busy: false,
            startup_project: None,
            pending_example: None,
            python_project_file: None,
            workspace_file: None,
            pending_model: None,
            external: false,
            selected_device: "cpu".into(),
            available_devices: vec!["cpu".into()],
            runs: [None, None],
            branches: Vec::new(),
            branch_origin: [None, None],
            pending_branch: None,
            lens: [vec![], vec![]],
            focus: 0,
            position: Position::Decode { index: 0 },
            layer: 14,
            basis: None,
            baseline_basis: false,
            pending_fix: None,
            knowledge: None,
            pending_pair: None,
            knowledge_index: None,
            home_pending: None,
            tool_session: None,
            tool_import: None,
            workflow_runs: BTreeMap::new(),
            script_report: None,
            prefs: Preferences::open().ok(),
            latest_prompt: None,
            formatted_tokens: false,
            preview_cancel: Arc::default(),
            backup_active: false,
            backup_again: false,
            event_proxy,
        }
    }

    fn send(&mut self, view: &WebView, command: Command, message: &str) -> Result<()> {
        anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта или остановите его");
        self.cancel.store(false, Ordering::Relaxed);
        self.tx
            .send(command)
            .map_err(|_| anyhow::anyhow!("Поток инференса завершился"))?;
        self.busy = true;
        emit(
            view,
            "status",
            json!({"message":message,"busy":true,"loaded":self.loaded}),
        );
        Ok(())
    }

    fn record_recent_project(&self, view: &WebView, path: &std::path::Path) {
        if let Some(prefs) = &self.prefs {
            if prefs.mark_workspace(path).is_ok() {
                self.prefs_menu(view);
            }
        }
    }

    fn open_pending_example(&mut self, view: &WebView) {
        if let Some(example) = self.pending_example.take() {
            if let Some(path) = example["dataset"].as_str() {
                let path = std::path::Path::new(path);
                self.python_project_file = user_project_file(path);
                self.workspace_file = None;
                self.record_recent_project(view, path);
            }
            emit(view, "python_example", example);
        }
    }

    fn prefs_menu(&self, view: &WebView) {
        if let Some(prefs) = self.prefs.as_ref() {
            let recent = prefs.recent().unwrap_or_default();
            let names:Vec<_>=recent.iter().map(|p|json!({
                "name":p.file_name().unwrap_or_default().to_string_lossy(),"path":p.display().to_string(),"available":p.is_file()
            })).collect();
            emit(
                view,
                "recent",
                json!({"items":names,"recovery":prefs.recovery_source().is_file()}),
            );
        }
    }

    fn backup(&mut self) {
        let Some(prefs) = self.prefs.as_ref() else {
            return;
        };
        if self.runs.iter().all(Option::is_none) && self.knowledge.is_none() {
            return;
        }
        if self.backup_active {
            self.backup_again = true;
            return;
        }
        let path = prefs.recovery_path();
        let runs = self.runs.clone();
        let basis = self.basis.clone();
        let baseline = self.baseline_basis;
        let branches = self.branches.clone();
        let project = self.knowledge.clone();
        let prompt = self
            .latest_prompt
            .clone()
            .or_else(|| runs[self.focus].as_ref().map(|r| r.prompt.clone()))
            .unwrap_or_default();
        let proxy = self.event_proxy.clone();
        self.backup_active = true;
        std::thread::spawn(move || {
            let result = workspace::save_project(
                &path,
                &runs,
                basis.as_ref(),
                baseline,
                &prompt,
                &branches,
                project.as_ref(),
            );
            let _ = proxy.send_event(Signal::Backup(result));
        });
    }

    fn open_workspace(
        &mut self,
        view: &WebView,
        path: &std::path::Path,
        recent: bool,
    ) -> Result<()> {
        anyhow::ensure!(!self.busy, "Завершите текущий прогон");
        if path
            .extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("aml"))
            && adaptml::workflow_example::inspect(path)?.is_some()
        {
            return self.select_startup_project(view, path.to_owned());
        }
        let config = self.config.as_ref().context("Сначала откройте модель")?;
        let workspace = workspace::load(path, config.num_hidden_layers, config.hidden_size)?;
        let (weights, tokenizer) = self
            .identity
            .as_ref()
            .context("Дождитесь загрузки модели")?;
        anyhow::ensure!(
            workspace
                .runs
                .iter()
                .flatten()
                .map(Box::as_ref)
                .chain(workspace.branches.iter().map(|b| b.run.as_ref()))
                .all(|r| &r.weights_sha256 == weights && &r.tokenizer_sha256 == tokenizer),
            "Для рабочей области нужны исходные веса и токенизатор"
        );
        anyhow::ensure!(
            workspace.knowledge.as_ref().and_then(|p| p.model.as_ref())
                .is_none_or(|m| &m.weights == weights && &m.tokenizer == tokenizer),
            "This project requires its original model weights and tokenizer. Select the matching model."
        );
        self.python_project_file = None;
        self.workspace_file = if recent {
            user_project_file(path)
        } else {
            None
        };
        emit(view, "workspace_project", Value::Null);
        self.runs = workspace.runs;
        self.tool_session = None;
        self.workflow_runs.clear();
        self.tool_import = None;
        self.knowledge = workspace.knowledge;
        self.home_pending = None;
        emit(view, "home_trace", Value::Null);
        self.pending_pair = None;
        self.knowledge_index = None;
        self.branches = workspace.branches;
        self.branch_origin = [None, None];
        self.pending_branch = None;
        self.basis = workspace.basis;
        self.baseline_basis = workspace.baseline_basis;
        self.latest_prompt = Some(workspace.prompt.clone());
        let slot = usize::from(self.runs[0].is_none());
        emit(view, "prompt", json!({"text":workspace.prompt}));
        self.tokenize(view, &workspace.prompt)?;
        self.focus = slot;
        self.position = Position::Decode { index: 0 };
        if self.basis.is_none() {
            self.refit_pca();
        }
        self.select(view, slot, Position::Decode { index: 0 });
        self.publish_knowledge(view);
        if self.knowledge.is_some() {
            emit(view, "knowledge_open", Value::Null);
        }
        if recent {
            if let Some(prefs) = &self.prefs {
                prefs.mark_workspace(path)?;
            }
        }
        self.prefs_menu(view);
        self.status(view, "Рабочее пространство открыто", false);
        Ok(())
    }

    fn knowledge(&self) -> Result<&Knowledge> {
        self.knowledge
            .as_ref()
            .context("Создайте Knowledge project или откройте шаблон")
    }

    fn knowledge_adapter(&self) -> Option<Box<Adapter>> {
        let project = self.knowledge.as_ref()?;
        let digest = self.runs[self.focus]
            .as_ref()
            .and_then(|r| r.adapter_sha256.as_deref());
        if let Some(digest) = digest {
            for task in project.workflows.tasks.values() {
                if let Some(a) = &task.adapter {
                    if adaptml::training::fingerprint(a).is_ok_and(|s| s == digest) {
                        return Some(Box::new(a.clone()));
                    }
                }
            }
        }
        project.adapter.clone().map(Box::new)
    }

    fn bind_knowledge_model(&mut self) {
        if let (Some((weights, tokenizer)), Some(project)) = (&self.identity, &mut self.knowledge) {
            project.model = Some(ModelIdentity {
                weights: weights.clone(),
                tokenizer: tokenizer.clone(),
            });
        }
    }

    fn publish_knowledge(&self, view: &WebView) {
        let value=self.knowledge.as_ref().map(|project|{
            let mut workflows=project.workflows.clone();workflows.migrate(project.tool_studio.as_ref());
            let documents:Vec<_>=project.documents.iter().map(|d|json!({
                "name":d.name,"sha256":d.sha256,"pages":d.pages.len(),"bytes":d.original.len()
            })).collect();
            let adapter=project.adapter.as_ref().map(|a|json!({"rank":a.rank,"alpha":a.alpha,
                "parameters":if a.modules.is_empty(){a.a.len()+a.b.len()}else{a.modules.iter().map(|m|m.a.len()+m.b.len()).sum::<usize>()},"target":a.target(),"matrices":a.matrix_names(),"report":a.report}));
            json!({"name":project.name,"goal":project.goal,"documents":documents,
                "workflows":workflows.view(),"workflow_inspect_ready":self.workflow_runs.contains_key(&workflows.active),
                "home":project.home,"home_pending":self.home_pending.is_some(),"manual_demo":project.manual_demo,
                "tool_studio":project.tool_studio,"tool_session":self.tool_session,
                "training_defaults":project.manual_demo.then(adaptml::training::manual_config),
                "dataset":project.dataset.as_ref().map(|d|json!({"counts":d.counts(),"total":d.rows.len(),
                    "preview":d.rows.iter().filter(|r|r.split==Split::Validation).take(4).collect::<Vec<_>>()})),
                "starter_question":project.dataset.as_ref().and_then(|d|d.rows.iter().find(|r|r.split==Split::Test)).map(|r|&r.question),
                "retrieval":project.retrieval,"index_chunks":self.knowledge_index,"adapter":adapter,"report":project.report,
                "bound":project.model.is_some(),
                "qwen_loaded":self.config.as_ref().is_some_and(|c|c.model_type=="qwen2"),
                "gguf_ready":self.identity.as_ref().is_some_and(|(w,t)|adaptml::gguf_export::available(w,t,&self.model_dir)),
                "available":self.identity.as_ref().is_some_and(|(w,t)|project.model.as_ref().is_none_or(|m|&m.weights==w&&&m.tokenizer==t)),
                "inspect_ready":self.pending_pair.is_some()})
        });
        emit(view, "knowledge", json!(value));
    }

    fn select_startup_model(&mut self, view: &WebView, path: PathBuf) -> Result<()> {
        anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
        emit(view, "startup_selection", Value::Null);
        self.send(
            view,
            Command::Runtime(json!({"operation":"inspect","path":path})),
            "Checking model configuration…",
        )
    }
    fn select_startup_project(&mut self, view: &WebView, path: PathBuf) -> Result<()> {
        anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
        anyhow::ensure!(
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("aml")),
            "Select an AdaptML .aml project."
        );
        let path = path.canonicalize().context("Project file unavailable")?;
        anyhow::ensure!(
            path.is_file() && path.metadata()?.len() <= 256 * 1024 * 1024,
            "Project must be a file no larger than 256 MB."
        );
        self.pending_example = None;
        if let Some(info) = adaptml::workflow_example::inspect(&path)? {
            let (folder, settings) = adaptml::workflow_example::resolve(&path, &info)?;
            self.startup_project = None;
            self.pending_example = Some(settings);
            return self.select_startup_model(view, folder);
        }
        self.startup_project = Some(path.clone());
        emit(view, "startup_project", json!({"path":path}));
        // Only the bundled, model-independent examples get a suggested model.
        // Saved user workspaces may be bound to exact weight/tokenizer hashes.
        let root = std::env::current_exe()?
            .parent()
            .context("Application folder unavailable")?
            .join("projects");
        let example = [
            "Vacuum-Manual.aml",
            "Smart-Home.aml",
            "Document-Chat.aml",
            "Tool-Calling.aml",
            "Structured-Output.aml",
            "Response-Behavior.aml",
        ]
        .iter()
        .any(|file| {
            root.join(file)
                .canonicalize()
                .is_ok_and(|candidate| candidate == path)
        });
        if example {
            let preferred = crate::model_dir();
            let candidate = std::iter::once(preferred)
                .chain(
                    adaptml::model_runtime::local_models()
                        .iter()
                        .filter_map(|item| item["path"].as_str().map(PathBuf::from)),
                )
                .find(|dir| {
                    qwen::Config::from_dir(dir).is_ok()
                        && dir.join("tokenizer.json").is_file()
                        && adaptml::weights::WeightFiles::from_dir(dir).is_ok()
                });
            if let Some(model) = candidate {
                return self.select_startup_model(view, model);
            }
        }
        self.status(
            view,
            "Project selected. Choose a model with research tools.",
            false,
        );
        Ok(())
    }
    fn open_model(&mut self, view: &WebView, dir: PathBuf) -> Result<()> {
        anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
        self.pending_model = Some(dir.clone());
        if (cfg!(feature = "cuda") || !self.selected_device.starts_with("cuda:"))
            && qwen::Config::from_dir(&dir).is_ok()
        {
            self.send(
                view,
                Command::Load(dir, self.selected_device.clone()),
                "Loading and verifying Safetensors weights…",
            )
        } else {
            self.send(
                view,
                Command::Runtime(
                    json!({"operation":"load","path":dir,"device":self.selected_device}),
                ),
                "Loading model · Transformers…",
            )
        }
    }

    fn commit_native_model(&mut self, view: &WebView, dir: PathBuf) -> Result<()> {
        self.tool_session = None;
        self.workflow_runs.clear();
        let config = qwen::Config::from_dir(&dir)?;
        let files = adaptml::weights::WeightFiles::from_dir(&dir)?;
        let catalog = Catalog::from_weights(&files)?;
        self.layer = 14.min(config.num_hidden_layers.saturating_sub(1));
        self.external = false;
        emit(view, "runtime_capabilities", json!({"research":true}));
        if self.model_dir != dir {
            self.workspace_file = None;
            self.python_project_file = None;
        }
        self.model_dir = dir;
        self.catalog = Some(catalog);
        self.config = Some(config);
        self.weight_file = files.source;
        self.loaded = true;
        self.identity = None;
        self.runs = [None, None];
        self.branches.clear();
        self.branch_origin = [None, None];
        self.pending_branch = None;
        self.basis = None;
        self.lens = [vec![], vec![]];
        self.send_catalog(view);
        emit(
            view,
            "model",
            json!({
                "path": self.model_dir,
                "name": adaptml::model_runtime::model_name(&self.model_dir),
                "width": self.config.as_ref().map(|c| c.hidden_size),
                "layers": self.config.as_ref().map(|c| c.num_hidden_layers),
                "target_layer": self.layer, "device": self.selected_device, "backend": self.selected_device.to_uppercase(),
                "vocab":self.config.as_ref().map(|c|c.vocab_size),
                "script_target": engine::tokenize(&self.model_dir," Paris",false).ok().and_then(|v|v.into_iter().next()),
                "revision":self.model_dir.file_name().unwrap_or_default().to_string_lossy(),
                "version": VERSION, "concepts": BUILTINS.iter().map(|t| t.0).collect::<Vec<_>>(),
            }),
        );
        self.publish(view);
        Ok(())
    }

    fn send_catalog(&self, view: &WebView) {
        if let Some(catalog) = &self.catalog {
            emit(
                view,
                "catalog",
                json!({"file":self.weight_file,"items":catalog.entries}),
            );
        }
    }

    fn tokenize(&self, view: &WebView, prompt: &str) -> Result<()> {
        let formatted = self.formatted_tokens;
        let tokens = engine::tokenize(&self.model_dir, prompt, formatted)?;
        emit(
            view,
            "tokens",
            json!({"items": tokens, "prompt": prompt, "formatted": formatted}),
        );
        Ok(())
    }

    fn run(
        &mut self,
        view: &WebView,
        slot: usize,
        prompt: String,
        mut settings: Settings,
        debug: bool,
    ) -> Result<()> {
        if self.external {
            anyhow::ensure!(self.loaded && slot == 0 && !debug, "This model supports Run Base only. Research instrumentation is not available for this architecture.");
            return self.send(
                view,
                Command::Runtime(
                    json!({"operation":"generate","prompt":prompt,"settings":settings}),
                ),
                "Generating · Transformers…",
            );
        }
        anyhow::ensure!(self.loaded && slot < 2, "Откройте модель для прогона");
        if slot == 0 {
            settings = Settings {
                max_tokens: settings.max_tokens,
                layer: settings.layer,
                inspect_prompt: settings.inspect_prompt,
                sampling: settings.sampling,
                ..Settings::default()
            };
        }
        self.latest_prompt = Some(prompt.clone());
        self.tokenize(view, &prompt)?;
        self.send(
            view,
            Command::Run {
                slot,
                prompt,
                settings,
                breakpoints: debug,
            },
            &format!("Генерация {}…", if slot == 0 { "A" } else { "B" }),
        )
    }

    fn status(&self, view: &WebView, message: &str, error: bool) {
        emit(
            view,
            "status",
            json!({"message":message,"busy":self.busy,"loaded":self.loaded,"error":error}),
        );
    }

    fn event(&mut self, view: &WebView, event: WorkerEvent) -> Result<()> {
        let event = match event {
            WorkerEvent::PythonLine(line) => {
                if let Some(result) = serde_json::from_str::<Value>(&line)
                    .ok()
                    .and_then(|mut data| data.get_mut("adapter_result").map(Value::take))
                {
                    emit(view, "adapter_result", result);
                } else {
                    emit(view, "python_line", json!(line));
                }
                return Ok(());
            }
            WorkerEvent::RuntimeProgress(data) => {
                self.status(view, data["message"].as_str().unwrap_or("Working…"), false);
                return Ok(());
            }
            WorkerEvent::RuntimeResult(operation, mut data) => {
                self.busy = false;
                match operation.as_str() {
                    "devices" => {
                        self.available_devices = data["items"]
                            .as_array()
                            .context("Invalid device list")?
                            .iter()
                            .filter_map(|v| v["id"].as_str().map(str::to_owned))
                            .collect();
                        let preference = std::env::var("ADAPTML_DEVICE").ok();
                        self.selected_device = self
                            .available_devices
                            .iter()
                            .find(|id| Some(id.as_str()) == preference.as_deref())
                            .or_else(|| {
                                self.available_devices
                                    .iter()
                                    .find(|id| id.starts_with("cuda:"))
                            })
                            .cloned()
                            .unwrap_or_else(|| "cpu".into());
                        data["selected"] = json!(self.selected_device);
                        emit(view, "compute_devices", data);
                        self.status(
                            view,
                            "Select a model. Device changes take effect when loading.",
                            false,
                        );
                    }
                    "inspect" | "download" => {
                        let path =
                            PathBuf::from(data["path"].as_str().context("Model path missing")?);
                        let native = (cfg!(feature = "cuda")
                            || !self.selected_device.starts_with("cuda:"))
                            && qwen::Config::from_dir(&path).is_ok()
                            && path.join("tokenizer.json").is_file();
                        data["research"] = json!(native);
                        emit(view, "startup_selection", data);
                        emit(
                            view,
                            "startup_library",
                            json!(adaptml::model_runtime::local_models()),
                        );
                        if self.startup_project.is_some() && !native {
                            self.status(view, "This model supports text generation only. Select a model with research tools for the AML project.", true);
                        } else {
                            return self.open_model(view, path);
                        }
                    }
                    "load" => {
                        let dir = self.pending_model.take().context("Model folder missing")?;
                        let catalog =
                            Catalog::from_weights(&adaptml::weights::WeightFiles::from_dir(&dir)?)?;
                        self.weight_file = dir.clone();
                        if self.model_dir != dir {
                            self.workspace_file = None;
                            self.python_project_file = None;
                        }
                        self.model_dir = dir;
                        self.external = true;
                        self.config = None;
                        self.catalog = Some(catalog);
                        self.identity = None;
                        self.runs = [None, None];
                        self.branches.clear();
                        self.basis = None;
                        self.lens = [vec![], vec![]];
                        self.tool_session = None;
                        self.workflow_runs.clear();
                        self.loaded = true;
                        data["target_layer"] = json!(0);
                        data["concepts"] = json!([]);
                        data["backend"] = json!(format!(
                            "PyTorch {}",
                            data["device"].as_str().unwrap_or("cpu").to_uppercase()
                        ));
                        self.layer = 0;
                        self.publish(view);
                        emit(view, "model", data);
                        self.send_catalog(view);
                        emit(view, "runtime_capabilities", json!({"research":false}));
                        self.open_pending_example(view);
                        self.status(view, "Ready · text generation", false);
                    }
                    "generate" => {
                        emit(view, "external_output", data);
                        self.status(view, "Generation complete", false);
                    }
                    _ => {}
                }
                return Ok(());
            }
            WorkerEvent::Text(text) => {
                emit(view, "stream", json!({"text":text}));
                return Ok(());
            }
            WorkerEvent::Paused(frame) => {
                self.layer = frame.location.layer;
                self.publish(view);
                emit(view, "paused", json!(frame));
                return Ok(());
            }
            WorkerEvent::ScriptProgress(done, total) => {
                self.status(view, &format!("Измерения сценария · {done}/{total}"), false);
                return Ok(());
            }
            WorkerEvent::KnowledgeProgress(stage, done, total) => {
                emit(
                    view,
                    "knowledge_progress",
                    json!({"stage":stage,"done":done,"total":total}),
                );
                self.status(view, &format!("{stage} · {done}/{total}"), false);
                return Ok(());
            }
            other => other,
        };
        self.busy = false;
        emit(view, "debug_running", json!({"active":false}));
        emit(view, "stream", json!({"text": ""}));
        emit(view, "knowledge_progress", Value::Null);
        match event {
            WorkerEvent::DocumentAnswer(question, answer, run) => {
                self.bind_knowledge_model();
                self.workflow_runs.insert("documents".into(), run);
                let p = self.knowledge.as_mut().context("Project closed")?;
                p.workflows
                    .document_history
                    .push(json!({"question":question,"answer":answer}));
                if p.workflows.document_history.len() > 20 {
                    p.workflows.document_history.remove(0);
                }
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "Document answer ready", false);
            }
            WorkerEvent::Adaptation(output) => {
                use adaptml::adaptation::Output;
                self.bind_knowledge_model();
                match output {
                    Output::Run(kind, result, run) => {
                        let task = self
                            .knowledge
                            .as_mut()
                            .context("Project closed")?
                            .workflows
                            .tasks
                            .get_mut(&kind)
                            .context("Task missing")?;
                        task.history.push(result);
                        if task.history.len() > 20 {
                            task.history.remove(0);
                        }
                        self.workflow_runs.insert(kind, run);
                    }
                    Output::Evaluation(kind, report) => {
                        let task = self
                            .knowledge
                            .as_mut()
                            .context("Project closed")?
                            .workflows
                            .tasks
                            .get_mut(&kind)
                            .context("Task missing")?;
                        task.reports.push(report);
                        if task.reports.len() > 10 {
                            task.reports.remove(0);
                        }
                        task.step = "evaluate".into();
                    }
                    Output::Trained(kind, revision, adapter) => {
                        let task = self
                            .knowledge
                            .as_mut()
                            .context("Project closed")?
                            .workflows
                            .tasks
                            .get_mut(&kind)
                            .context("Task missing")?;
                        task.adapter = Some(*adapter);
                        task.adapter_revision = Some(revision);
                        task.step = "evaluate".into();
                    }
                }
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "Workflow operation complete", false);
            }
            WorkerEvent::ToolStudio(output) => {
                use adaptml::tool_studio::Output;
                self.status(view, "Tool Studio ready", false);
                match output {
                    Output::Imported(tools) => {
                        self.tool_import = Some(tools.clone());
                        emit(view, "tool_import", json!(tools));
                    }
                    Output::Session(session) => {
                        if let Some(project) = &mut self.knowledge {
                            project.home = Some(session.state.clone());
                        }
                        self.tool_session = Some(session);
                        self.publish_knowledge(view);
                        self.backup();
                    }
                    Output::Evaluation(report) => emit(view, "tool_evaluation", report),
                    Output::Trained(adapter) => {
                        self.bind_knowledge_model();
                        self.knowledge.as_mut().context("Project closed")?.adapter = Some(*adapter);
                        self.publish_knowledge(view);
                        self.backup();
                        emit(view, "tool_trained", Value::Null);
                    }
                }
            }
            WorkerEvent::Ready(identity) => {
                if let Some(dir) = self.pending_model.take() {
                    self.commit_native_model(view, dir)?;
                }
                self.loaded = true;
                self.identity = Some(identity);
                self.open_pending_example(view);
                if let Some(path) = self.startup_project.clone() {
                    if let Err(error) = self.open_workspace(view, &path, true) {
                        self.loaded = false;
                        return Err(error);
                    }
                    self.startup_project = None;
                    emit(view, "startup_project", Value::Null);
                    return Ok(());
                }
                self.publish_knowledge(view);
                self.status(view, "Готово", false);
            }
            WorkerEvent::Example {
                a,
                b,
                position,
                lens,
            } => {
                let b_settings = b.settings.clone();
                self.focus = 0;
                self.position = Position::Input { index: position };
                self.layer = b_settings.layer;
                self.lens = lens;
                self.runs = [Some(a), Some(b)];
                self.branch_origin = [None, None];
                self.refit_pca();
                emit(
                    view,
                    "prompt",
                    json!({"text":"Explain how a neural network thinks."}),
                );
                self.tokenize(view, "Explain how a neural network thinks.")?;
                emit(view, "settings", json!(b_settings));
                self.publish(view);
                self.status(view, "Готово", false);
            }
            WorkerEvent::Generated(slot, run) => {
                self.status(
                    view,
                    &format!(
                        "{} · {} шагов · {:.2} с",
                        run.stop,
                        run.steps.len(),
                        run.elapsed_ms as f64 / 1000.
                    ),
                    false,
                );
                self.branch_origin[slot] = None;
                let branch_error = if slot == 1 {
                    if let Some(parent) = self.pending_branch.take() {
                        match workspace::check_archive(&self.branches, &run) {
                            Ok(()) => {
                                let id = self.next_branch_id()?;
                                self.branches.push(Branch {
                                    id,
                                    parent: Some(parent),
                                    name: format!("B{id}"),
                                    run: run.clone(),
                                });
                                self.branch_origin[slot] = Some(id);
                                None
                            }
                            Err(error) => Some(error),
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                self.runs[slot] = Some(run);
                self.focus = slot;
                self.position = Position::Decode { index: 0 };
                self.refit_pca();
                self.select(view, slot, Position::Decode { index: 0 });
                self.backup();
                if let Some(error) = branch_error {
                    self.status(view, &format!("{error}. Новый прогон доступен в B."), true);
                }
            }
            WorkerEvent::Replayed { slot, run, matches } => {
                self.runs[slot] = Some(run);
                self.publish(view);
                self.status(
                    view,
                    if matches {
                        "Повтор совпал по выходным токенам"
                    } else {
                        "Повтор разошёлся по выходным токенам"
                    },
                    !matches,
                );
            }
            WorkerEvent::Lens(a, b) => {
                self.lens = [a, b];
                self.publish(view);
                self.status(view, "Logit Lens рассчитан", false);
            }
            WorkerEvent::Attention(probe, comparison) => {
                emit(
                    view,
                    "attention",
                    json!({"a":probe,"b":comparison,"primary":if comparison.is_some(){0}else{self.focus}}),
                );
                self.status(view, "Внимание по выбранной позиции рассчитано", false);
            }
            WorkerEvent::Concept(name, layer, quick) => {
                emit(view, "concept", json!({"name":name,"layer":layer}));
                self.status(view, "Контрастный вектор готов", false);
                if quick {
                    let (prompt, mut settings) = self
                        .pending_fix
                        .take()
                        .context("Утрачены настройки Quick Fix")?;
                    settings.concept = name;
                    settings.layer = layer;
                    settings.strength = 2.0;
                    settings.mix.clear();
                    settings.boost_bytes = None;
                    settings.inspect_prompt = true;
                    emit(view, "settings", json!(settings));
                    emit(view, "prompt", json!({"text":prompt}));
                    self.run(view, 1, prompt, settings, false)?;
                }
            }
            WorkerEvent::Scan(scores) => {
                emit(view, "scan", json!(scores));
                self.status(view, "Скан концептов готов", false);
            }
            WorkerEvent::Script(report) => {
                self.status(
                    view,
                    if report.cancelled {
                        "Сценарий остановлен, частичные результаты доступны"
                    } else {
                        "Измерения сценария завершены"
                    },
                    false,
                );
                emit(view, "script_report", json!(report));
                self.script_report = Some(report);
            }
            WorkerEvent::KnowledgeTemplate(project) => {
                self.tool_session = None;
                self.workflow_runs.clear();
                self.tool_import = None;
                self.knowledge = Some(*project);
                self.home_pending = None;
                emit(view, "home_trace", Value::Null);
                self.pending_pair = None;
                self.knowledge_index = None;
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "Пример открыт", false);
                if self
                    .knowledge
                    .as_ref()
                    .is_some_and(|p| p.tool_studio.is_some())
                {
                    emit(view, "tool_open", Value::Null);
                }
            }
            WorkerEvent::HomeTrace(trace) => {
                if let Some(after) = &trace.after {
                    self.knowledge
                        .as_mut()
                        .context("Проект умного дома закрыт")?
                        .home = Some(after.clone());
                    self.home_pending = None;
                    self.backup();
                } else {
                    self.home_pending = Some(trace.call.clone());
                }
                self.publish_knowledge(view);
                emit(view, "home_trace", json!(trace));
                self.status(
                    view,
                    if trace.after.is_some() {
                        "Вызов Python выполнен"
                    } else {
                        "Остановлено перед вызовом Python"
                    },
                    false,
                );
            }
            WorkerEvent::KnowledgeImported(doc) => {
                self.knowledge
                    .get_or_insert_with(Knowledge::default)
                    .import(doc)?;
                self.knowledge_index = None;
                self.pending_pair = None;
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "Документ извлечён и добавлен", false);
            }
            WorkerEvent::KnowledgeIndex(count) => {
                self.knowledge_index = Some(count);
                self.publish_knowledge(view);
                self.status(view, &format!("Индекс BM25 · {count} фрагментов"), false);
            }
            WorkerEvent::KnowledgePair(pair) => {
                self.bind_knowledge_model();
                emit(
                    view,
                    "knowledge_answer",
                    json!({"question":pair.question,"a":pair.baseline_answer,"b":pair.candidate_answer,"a_mode":pair.baseline_mode,"mode":pair.candidate_mode}),
                );
                self.pending_pair = Some(pair);
                self.publish_knowledge(view);
                self.status(view, "Ответы baseline и выбранного метода готовы", false);
            }
            WorkerEvent::KnowledgeReport(report) => {
                self.bind_knowledge_model();
                self.knowledge
                    .as_mut()
                    .context("Утрачен Knowledge project")?
                    .report = Some(report);
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "Оценка на выбранной выборке завершена", false);
            }
            WorkerEvent::KnowledgeAdapter(adapter) => {
                self.bind_knowledge_model();
                let project = self
                    .knowledge
                    .as_mut()
                    .context("Утрачен Knowledge project")?;
                project.adapter = Some(*adapter);
                project.report = None;
                self.pending_pair = None;
                self.publish_knowledge(view);
                self.backup();
                self.status(view, "LoRA обучен. Запустите отдельную оценку.", false);
            }
            WorkerEvent::KnowledgeGgufExported(path) => {
                self.status(view, &format!("GGUF сохранён: {}", path.display()), false);
            }
            WorkerEvent::PythonFinished => self.status(view, "Python workflow completed", false),
            WorkerEvent::PythonLine(_) => (),
            WorkerEvent::Error(message) => {
                self.pending_model = None;
                self.pending_example = None;
                self.pending_fix = None;
                self.status(
                    view,
                    if self.cancel.load(Ordering::Relaxed) {
                        "Operation stopped. Previous completed runs are retained."
                    } else {
                        &message
                    },
                    !self.cancel.load(Ordering::Relaxed),
                );
            }
            WorkerEvent::Text(_)
            | WorkerEvent::RuntimeProgress(_)
            | WorkerEvent::RuntimeResult(..)
            | WorkerEvent::Paused(_)
            | WorkerEvent::ScriptProgress(..)
            | WorkerEvent::KnowledgeProgress(..) => {}
        }
        Ok(())
    }

    fn trace(&self, slot: usize) -> Option<&Trajectory> {
        let run = self.runs[slot].as_ref()?;
        match self.position {
            Position::Input { index } => {
                if !self.runs[self.focus].as_ref()?.same_input(run) {
                    return None;
                }
                run.prompt_layers.as_ref()?.get(index)
            }
            Position::Decode { index } => run.steps.get(index).map(|s| &s.layers),
        }
    }

    fn select(&mut self, view: &WebView, slot: usize, position: Position) {
        self.focus = slot;
        self.position = position;
        self.lens = [vec![], vec![]];
        self.publish(view);
    }

    fn refit_pca(&mut self) {
        let representative = |slot| {
            self.trace(slot).or_else(|| {
                let run = self.runs[slot].as_ref()?;
                run.steps.first().map(|s| &s.layers)
            })
        };
        let rows: Vec<_> = representative(0)
            .into_iter()
            .chain((!self.baseline_basis).then(|| representative(1)).flatten())
            .flat_map(|t| t.iter().map(Vec::as_slice))
            .collect();
        self.basis = math::PcaBasis::fit(&rows);
    }

    fn context_matches(&self) -> bool {
        self.runs[0]
            .as_ref()
            .zip(self.runs[1].as_ref())
            .is_some_and(|(a, b)| {
                a.same_input(b)
                    && match self.position {
                        Position::Input { .. } => true,
                        Position::Decode { index } => a
                            .steps
                            .iter()
                            .take(index)
                            .map(|s| s.id)
                            .eq(b.steps.iter().take(index).map(|s| s.id)),
                    }
            })
    }

    fn next_branch_id(&self) -> Result<u32> {
        self.branches
            .iter()
            .map(|b| b.id)
            .max()
            .unwrap_or_default()
            .checked_add(1)
            .context("Исчерпан диапазон идентификаторов веток")
    }

    fn publish(&self, view: &WebView) {
        let summary: Vec<_> = self.runs.iter().map(|run| run.as_ref().map(|r| json!({
            "prompt":r.prompt, "text":r.text, "elapsed_ms":r.elapsed_ms, "first_token_ms":r.first_token_ms,
            "input_tokens":r.input_tokens.iter().map(|t| json!({"id":t.id,"piece":t.piece})).collect::<Vec<_>>(),
            "steps":r.steps.iter().map(|s| json!({"id":s.id,"piece":s.piece,"entropy":s.entropy,"margin":s.margin})).collect::<Vec<_>>(),
            "strength":r.settings.strength, "mix":r.settings.mix, "has_vector":r.applied_shift.is_some(),
            "stop":r.stop,
            "layer_profile":r.layer_profile,
        }))).collect();
        let same_input = self.runs[0]
            .as_ref()
            .zip(self.runs[1].as_ref())
            .is_some_and(|(a, b)| a.same_input(b));
        let difference = self.runs[0]
            .as_ref()
            .zip(self.runs[1].as_ref())
            .and_then(|(a, b)| a.first_difference(b));
        let a = self.trace(0);
        let b = self.trace(1);
        let rows: Vec<_> = a
            .into_iter()
            .chain(b)
            .flat_map(|t| t.iter().map(Vec::as_slice))
            .collect();
        let coords = self
            .basis
            .as_ref()
            .map_or_else(|| vec![[0.; 3]; rows.len()], |basis| basis.transform(&rows));
        let a_len = a.map_or(0, Vec::len);
        let a_layer = a.and_then(|t| t.get(self.layer));
        let b_layer = b.and_then(|t| t.get(self.layer));
        let metrics = a_layer.zip(b_layer).map(|(a, b)| math::distance(a, b));
        let layer_values = match (a_layer, b_layer) {
            (Some(a), Some(b)) => a.iter().zip(b).map(|(a, b)| b - a).collect(),
            (Some(a), None) | (None, Some(a)) => a.to_vec(),
            _ => Vec::new(),
        };
        let current = self.runs[self.focus].as_ref().and_then(|r| match self.position {
            Position::Input { index } => r.input_tokens.get(index).map(|t| {
                let user = self.config.as_ref().map_or(0..0, |config| engine::user_range(config,&r.prompt));
                let user_byte = (t.end > user.start && t.start < user.end).then(|| (t.start.saturating_sub(user.start),t.end.saturating_sub(user.start)));
                let user_index = r.input_tokens[..index].iter().filter(|t| t.end > user.start && t.start < user.end).count();
                json!({"kind":"input","token":t,"index":index,"user_index":user_index,"user_byte":user_byte,"prompt":r.prompt})
            }),
            Position::Decode { index } => r.steps.get(index).map(|s| json!({
                "kind":"decode","token":{"id":s.id,"piece":s.piece},"index":index,
                "position":s.context_position,"choices":s.choices,"margin":s.margin,"entropy":s.entropy,
                "sampling_probability":s.sampling_probability,
            })),
        });
        let branches: Vec<_> = self
            .branches
            .iter()
            .map(|b| json!({"id":b.id,"parent":b.parent,"name":b.name,"steps":b.run.steps.len()}))
            .collect();
        emit(
            view,
            "view",
            json!({"runs":summary,"focus":self.focus,"layer":self.layer,
            "a":&coords[..a_len],"b":&coords[a_len..],"metrics":metrics,"layer_values":layer_values,
            "lens":&self.lens,"current":current,"same_input":same_input,"same_prefix":self.context_matches(),
            "difference":difference, "can_lens":!rows.is_empty(),"explained":self.basis.as_ref().map(|b|b.explained),
            "branches":branches,"branch_origin":self.branch_origin,"pending_branch":self.pending_branch}),
        );
    }

    fn first_difference(&mut self, view: &WebView) {
        if let (Some(a), Some(b)) = (&self.runs[0], &self.runs[1]) {
            if !a.same_input(b) {
                self.status(
                    view,
                    "Входные токены уже различаются. Сравните промпты A и B.",
                    false,
                );
            } else if let Some(index) = a.first_difference(b) {
                let slot = usize::from(index >= a.steps.len());
                self.select(view, slot, Position::Decode { index });
                self.status(
                    view,
                    &format!("Первое расхождение · шаг {}", index + 1),
                    false,
                );
            } else {
                self.status(view, "Входные и выходные токены совпали", false);
            }
        }
    }

    fn lens(&mut self, view: &WebView) -> Result<()> {
        let candidates = match self.position {
            Position::Decode { index } => self
                .runs
                .iter()
                .flatten()
                .filter_map(|r| r.steps.get(index))
                .map(|s| s.id)
                .collect(),
            _ => vec![],
        };
        self.send(
            view,
            Command::Lens {
                a: self.trace(0).cloned(),
                b: self.trace(1).cloned(),
                candidates,
                adapter_ids: self
                    .runs
                    .each_ref()
                    .map(|run| run.as_ref().and_then(|r| r.adapter_sha256.clone())),
                adapter: self.knowledge_adapter(),
            },
            "Вычисляю Logit Lens по слоям…",
        )
    }

    fn workflow_action(&mut self, view: &WebView, operation: &str, data: Value) -> Result<()> {
        use adaptml::adaptation::{self, Task, TaskProject};
        anyhow::ensure!(!self.busy, "Wait for the current operation to finish");
        let p = self.knowledge.get_or_insert_with(Knowledge::default);
        p.workflows.migrate(p.tool_studio.as_ref());
        let kind = data["kind"]
            .as_str()
            .unwrap_or(&p.workflows.active)
            .to_owned();
        anyhow::ensure!(
            ["documents", "tools", "structured", "behavior"].contains(&kind.as_str()),
            "Unknown workflow"
        );
        if operation == "adapter_matrix" {
            let adapter = if kind == "documents" {
                p.adapter.as_ref()
            } else {
                p.workflows
                    .tasks
                    .get(&kind)
                    .and_then(|task| task.adapter.as_ref())
            }
            .context("No trained adapter for this task")?;
            let matrix = data["matrix"].as_str().context("Matrix missing")?;
            let offset = usize::try_from(
                data["offset"]
                    .as_u64()
                    .context("Non-negative matrix offset required")?,
            )?;
            let mut page = adapter.matrix_page(matrix, offset)?;
            page["kind"] = json!(kind);
            page["project"] = json!(p.name);
            emit(view, "adapter_matrix", page);
            return Ok(());
        }
        if operation == "select" {
            p.workflows.active = kind.clone();
            if kind != "documents" {
                p.workflows
                    .tasks
                    .entry(kind)
                    .or_insert_with(TaskProject::default);
            }
        } else if operation == "document_state" {
            if let Some(step) = data["step"].as_str() {
                p.workflows.document_step = step.into();
            }
            if let Some(q) = data["question"].as_str() {
                anyhow::ensure!(q.len() <= 1600, "Question exceeds 1600 bytes");
                p.workflows.document_question = q.into();
            }
        } else if operation == "document_ask" {
            let question = data["question"]
                .as_str()
                .context("Question missing")?
                .to_owned();
            p.workflows.document_question = question.clone();
            let project = Box::new(p.clone());
            return self.send(
                view,
                Command::DocumentAsk {
                    project,
                    question,
                    adapted: data["adapted"] == true,
                },
                "Retrieving sources and generating answer…",
            );
        } else if operation == "search" {
            let query = data["question"].as_str().context("Question missing")?;
            let index = adaptml::knowledge::Index::build(&p.documents, &p.retrieval)?;
            emit(
                view,
                "workflow_search",
                json!(index.search(query, p.retrieval.top_k)),
            );
            return Ok(());
        } else if operation == "inspect" {
            let run = self
                .workflow_runs
                .get(&kind)
                .context("Generate a response in this workflow first")?
                .clone();
            let mut archive = self.branches.clone();
            for slot in 0..2 {
                if let Some(old) = self.runs[slot]
                    .as_ref()
                    .filter(|_| self.branch_origin[slot].is_none())
                {
                    workspace::check_archive(&archive, old)?;
                    let id = archive.last().map_or(0, |b| b.id) + 1;
                    archive.push(Branch {
                        id,
                        parent: None,
                        name: format!("Before workflow inspection {}", slot + 1),
                        run: old.clone(),
                    });
                }
            }
            let text = run.prompt.clone();
            self.branches = archive;
            self.runs = [Some(run), None];
            self.branch_origin = [None, None];
            self.pending_branch = None;
            self.focus = 0;
            self.position = Position::Decode { index: 0 };
            self.refit_pca();
            emit(view, "prompt", json!({"text":text}));
            self.tokenize(view, &text)?;
            self.select(view, 0, Position::Decode { index: 0 });
            emit(view, "knowledge_research", Value::Null);
            self.backup();
            return Ok(());
        } else if operation == "export" {
            let base = self.model_dir.clone();
            let project = p.clone();
            if let Some(parent) = rfd::FileDialog::new()
                .set_title("Choose parent folder for a new export package")
                .pick_folder()
            {
                let stamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)?
                    .as_millis();
                let folder = parent.join(format!("AdaptML-{kind}-{stamp}"));
                std::fs::create_dir(&folder)?;
                workspace::save_project(
                    &folder.join("project.aml"),
                    &[None, None],
                    None,
                    false,
                    "",
                    &[],
                    Some(&project),
                )?;
                let contract = if kind == "documents" {
                    json!({"kind":kind,"retrieval":project.retrieval,"report":project.report})
                } else {
                    serde_json::to_value(
                        project
                            .workflows
                            .tasks
                            .get(&kind)
                            .context("Configure the task first")?,
                    )?
                };
                std::fs::write(
                    folder.join("workflow.json"),
                    serde_json::to_vec_pretty(&contract)?,
                )?;
                let adapter = if kind == "documents" {
                    project.adapter.as_ref()
                } else {
                    project
                        .workflows
                        .tasks
                        .get(&kind)
                        .and_then(|t| t.adapter.as_ref())
                };
                if let Some(a) = adapter {
                    std::fs::write(folder.join("adaptml-adapter.safetensors"), a.bytes()?)?;
                }
                std::fs::write(folder.join("README.txt"),format!("AdaptML workflow package\nType: {kind}\nBase model: {}\nModel identity: {:?}\nWeights are not included. Open project.aml with the matching base model in AdaptML.\nThe optional adapter is AdaptML LoRA, not a standard PEFT adapter. External runtimes require conversion or a supported merged GGUF export.\nworkflow.json preserves the contract, scenarios, raw outputs and evaluation reports.\nNative generation: greedy, up to 128 tokens for contract tasks; 512-token input limit. Document chat uses BM25 and the saved retrieval settings.\nThe exact model prompts are recorded with generated outputs. No tool implementation is required or executed.\n",base.display(),project.model))?;
                self.status(view, &format!("Exported {}", folder.display()), false);
            }
            return Ok(());
        } else if operation == "export_gguf" {
            let mut project = p.clone();
            if kind != "documents" {
                project.adapter = project
                    .workflows
                    .tasks
                    .get(&kind)
                    .and_then(|t| t.adapter.clone());
            }
            anyhow::ensure!(
                project.adapter.is_some(),
                "Train an adapter before merged GGUF export"
            );
            let (w, t) = self.identity.as_ref().context("Load the base model")?;
            anyhow::ensure!(
                adaptml::gguf_export::available(w, t, &self.model_dir),
                "No verified GGUF template for this base model"
            );
            if let Some(output) = rfd::FileDialog::new()
                .set_file_name(format!("AdaptML-{kind}-F16.gguf"))
                .add_filter("GGUF", &["gguf"])
                .save_file()
            {
                return self.send(
                    view,
                    Command::KnowledgeExportGguf {
                        project: Box::new(project),
                        directory: self.model_dir.clone(),
                        output,
                    },
                    "Exporting merged GGUF…",
                );
            }
            return Ok(());
        } else {
            anyhow::ensure!(
                adaptation::KINDS.contains(&kind.as_str()),
                "Select a contract or behavior workflow"
            );
            let task = p.workflows.tasks.entry(kind.clone()).or_default();
            match operation {
                "example" => {
                    anyhow::ensure!(task.cases.is_empty()&&task.history.is_empty()&&task.adapter.is_none(),"Example would replace existing work. Create a new project to load another example.");
                    *task = TaskProject::example(&kind);
                }
                "state" => {
                    if let Some(step) = data["step"].as_str() {
                        task.step = step.into();
                    }
                    if let Some(draft) = data["draft"].as_str() {
                        anyhow::ensure!(draft.len() <= 4000, "Request too long");
                        task.draft = draft.into();
                    }
                }
                "save" => {
                    let mut updated: TaskProject = serde_json::from_value(data["task"].clone())?;
                    updated.adapter = task.adapter.clone();
                    updated.adapter_revision = task.adapter_revision.clone();
                    updated.history = task.history.clone();
                    updated.reports = task.reports.clone();
                    updated.validate(&kind)?;
                    *task = updated;
                }
                "import_contract" => {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("JSON contract", &["json"])
                        .pick_file()
                    {
                        anyhow::ensure!(
                            path.metadata()?.len() <= 128 * 1024,
                            "Contract file exceeds 128 KB"
                        );
                        let schema = adaptation::import_contract(serde_json::from_slice(
                            &std::fs::read(path)?,
                        )?)?;
                        let mut updated = task.clone();
                        updated.schema = schema;
                        updated.validate(&kind)?;
                        *task = updated;
                    }
                }
                "import_cases" => {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("JSON scenarios", &["json"])
                        .pick_file()
                    {
                        anyhow::ensure!(
                            path.metadata()?.len() <= 1024 * 1024,
                            "Scenario file exceeds 1 MB"
                        );
                        let mut updated = task.clone();
                        let cases: Vec<adaptation::Example> =
                            serde_json::from_slice(&std::fs::read(path)?)?;
                        updated.cases.extend(cases);
                        updated.validate(&kind)?;
                        *task = updated;
                    }
                }
                "review" => {
                    let report = data["report"].as_u64().context("Report index missing")? as usize;
                    let row = data["row"].as_u64().context("Row index missing")? as usize;
                    let version = data["version"].as_str().context("Version missing")?;
                    anyhow::ensure!(["base", "adapter"].contains(&version), "Invalid version");
                    let r = task.reports.get_mut(report).context("Report missing")?["rows"]
                        .as_array_mut()
                        .context("Rows missing")?
                        .get_mut(row)
                        .context("Row missing")?
                        .get_mut(version)
                        .context("Result missing")?;
                    adaptml::adaptation::review_result(r, data["accepted"] == true);
                }
                "run" | "evaluate" | "train" => {
                    anyhow::ensure!(self.loaded&&!self.external,"This workflow requires a native research model; Transformers generation alone cannot train or inspect it");
                    if let Some(identity) = &p.model {
                        let (w, t) = self.identity.as_ref().context("Load a model")?;
                        anyhow::ensure!(
                            &identity.weights == w && &identity.tokenizer == t,
                            "Load the model bound to this project"
                        );
                    }
                    let project = task.clone();
                    let command = match operation {
                        "run" => Task::Run {
                            kind,
                            project,
                            input: data["input"].as_str().context("Request missing")?.into(),
                            adapted: data["adapted"] == true,
                        },
                        "evaluate" => Task::Evaluate {
                            kind,
                            project,
                            split: data["split"].as_str().unwrap_or("test").into(),
                        },
                        _ => Task::Train {
                            kind,
                            project,
                            config: serde_json::from_value(data["config"].clone())?,
                        },
                    };
                    return self.send(
                        view,
                        Command::Adaptation(command),
                        "Running adaptation workflow…",
                    );
                }
                _ => anyhow::bail!("Unknown workflow action"),
            }
        }
        self.publish_knowledge(view);
        self.backup();
        self.status(view, "Workflow saved", false);
        Ok(())
    }

    fn tool_action(&mut self, view: &WebView, operation: &str, data: Value) -> Result<()> {
        if operation == "open" {
            self.workflow_action(view, "select", json!({"kind":"tools"}))?;
            emit(view, "knowledge_open", Value::Null);
            return Ok(());
        }
        use adaptml::tool_studio::{Session, Studio, Task};
        anyhow::ensure!(!self.busy, "Wait for the current operation to finish");
        if operation == "open" {
            let p = self.knowledge.get_or_insert_with(Knowledge::smart_home);
            p.tool_studio.get_or_insert_with(Studio::default);
            p.home.get_or_insert_with(home::State::default);
            self.publish_knowledge(view);
            emit(view, "tool_open", Value::Null);
            return Ok(());
        }
        let project = self
            .knowledge
            .as_ref()
            .context("Open a Tool Studio project")?;
        let mut studio = project.tool_studio.clone().unwrap_or_default();
        match operation {
            "import" => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Add Python tools (static inspection)")
                    .add_filter("Python source", &["py"])
                    .pick_file()
                {
                    anyhow::ensure!(
                        path.metadata()?.len() <= 131072,
                        "Python source exceeds 128 KB"
                    );
                    self.send(
                        view,
                        Command::ToolStudio(Task::Import(std::fs::read_to_string(path)?)),
                        "Inspecting Python declarations without execution…",
                    )?;
                }
                return Ok(());
            }
            "accept_import" => {
                let tools = self
                    .tool_import
                    .take()
                    .context("No inspected file pending")?;
                let names = data["names"].as_array().context("Select functions")?;
                for mut t in tools {
                    if names.contains(&json!(t.name)) {
                        t.enabled = true;
                        t.confirm = true;
                        studio.tools.push(t);
                    }
                }
            }
            "configure" => {
                let t = studio
                    .tools
                    .iter_mut()
                    .find(|t| Some(t.name.as_str()) == data["name"].as_str())
                    .context("Unknown tool")?;
                if let Some(v) = data["enabled"].as_bool() {
                    t.enabled = v;
                }
                if let Some(v) = data["confirm"].as_bool() {
                    t.confirm = if t.source.is_some() { true } else { v };
                }
                if let Some(v) = data["description"].as_str() {
                    t.description = v.into();
                }
            }
            "save_case" => {
                let c: adaptml::tool_studio::Case = serde_json::from_value(data["case"].clone())?;
                if let Some(i) = data["index"].as_u64() {
                    *studio.cases.get_mut(i as usize).context("Unknown test")? = c;
                } else {
                    studio.cases.push(c);
                }
            }
            "delete_case" => {
                let i = data["index"].as_u64().context("Missing test index")? as usize;
                anyhow::ensure!(i < studio.cases.len(), "Unknown test");
                studio.cases.remove(i);
            }
            "reset" => {
                self.knowledge.as_mut().unwrap().home = Some(home::State::default());
            }
            "reject" => {
                let mut s = self.tool_session.take().context("No pending call")?;
                anyhow::ensure!(s.phase == "pending", "Call is no longer pending");
                s.phase = "rejected".into();
                self.tool_session = Some(s);
                self.publish_knowledge(view);
                return Ok(());
            }
            "run" | "execute" | "evaluate" | "train" => {
                anyhow::ensure!(
                    self.loaded && !self.external,
                    "Load a native research model first"
                );
                let use_adapter = if operation == "execute" {
                    self.tool_session.as_ref().is_some_and(|s| s.use_adapter)
                } else {
                    data["use_adapter"].as_bool() == Some(true)
                };
                let adapter = if use_adapter {
                    Some(Box::new(
                        project.adapter.clone().context("No trained adapter")?,
                    ))
                } else {
                    None
                };
                let task = match operation {
                    "run" => {
                        self.tool_session = None;
                        Task::Run {
                            studio,
                            adapter,
                            session: Session {
                                text: data["text"].as_str().context("Missing request")?.into(),
                                environment: data["environment"]
                                    .as_str()
                                    .unwrap_or("simulation")
                                    .into(),
                                debug: data["debug"].as_bool().unwrap_or(false),
                                state: project.home.clone().unwrap_or_default(),
                                decision: None,
                                raw: String::new(),
                                result: None,
                                reply: None,
                                phase: "running".into(),
                                error: None,
                                use_adapter,
                            },
                        }
                    }
                    "execute" => {
                        let session = self.tool_session.take().context("No pending call")?;
                        anyhow::ensure!(session.phase == "pending", "Call already consumed");
                        Task::Execute {
                            studio,
                            session,
                            adapter,
                        }
                    }
                    "evaluate" => Task::Evaluate {
                        studio,
                        adapter: project.adapter.clone().map(Box::new),
                    },
                    _ => {
                        self.tool_session = None;
                        let config = if data["config"].is_null() {
                            TrainConfig::default()
                        } else {
                            serde_json::from_value(data["config"].clone())?
                        };
                        Task::Train { studio, config }
                    }
                };
                self.publish_knowledge(view);
                return self.send(
                    view,
                    Command::ToolStudio(task),
                    match operation {
                        "run" => "Model is choosing a tool…",
                        "execute" => "Executing approved Python call…",
                        "train" => "Training LoRA / QLoRA adapter…",
                        _ => "Evaluating held-out tool decisions…",
                    },
                );
            }
            _ => anyhow::bail!("Unknown Tool Studio operation"),
        }
        studio.validate()?;
        self.knowledge.as_mut().unwrap().tool_studio = Some(studio);
        self.tool_session = None;
        self.publish_knowledge(view);
        self.backup();
        self.status(view, "Tool Studio updated", false);
        Ok(())
    }

    fn action(&mut self, view: &WebView, window: &Window, event: Action) -> Result<()> {
        if self.external
            && !matches!(
                &event,
                Action::OpenWeights
                    | Action::NewWorkspace { .. }
                    | Action::SelectStartupProject { .. }
                    | Action::OpenRuns
                    | Action::ExampleDataset { .. }
                    | Action::ExportDataset { .. }
                    | Action::AdapterOperation { .. }
                    | Action::AdapterReceipt { .. }
                    | Action::DatasetPreview { .. }
                    | Action::DatasetSplit { .. }
                    | Action::BenchmarkSample { .. }
                    | Action::ReadTensor { .. }
                    | Action::Run { .. }
                    | Action::Cancel
                    | Action::Window { .. }
                    | Action::SaveLayout { .. }
                    | Action::UiLanguage { .. }
                    | Action::PythonWorkflow { .. }
                    | Action::PythonPath { .. }
                    | Action::Draft { .. }
                    | Action::OpenModel
                    | Action::OpenSmallModel
                    | Action::OpenQwenModel
                    | Action::OpenPrompt
                    | Action::SavePrompt { .. }
                    | Action::BrowseStartupModel
                    | Action::DownloadModel { .. }
                    | Action::SelectLocalModel { .. }
                    | Action::RefreshLocalModels
                    | Action::SelectDevice { .. }
            )
        {
            anyhow::bail!("This architecture supports text generation only. Research tools require an instrumented native model.");
        }
        match event {
            Action::AdapterOperation {
                mut settings,
                mut options,
            } => {
                anyhow::ensure!(!self.busy, "Wait for the current operation");
                anyhow::ensure!(
                    settings["model"].as_str().is_some_and(|s| !s.is_empty()),
                    "Select a model"
                );
                if options["action"] == "export" {
                    let kind = options["kind"].as_str().unwrap_or("");
                    anyhow::ensure!(
                        matches!(kind, "adapter" | "separate" | "merged"),
                        "Unknown export format"
                    );
                    let Some(path) = rfd::FileDialog::new()
                        .set_title("Choose a new export folder")
                        .set_file_name(format!("model-{kind}"))
                        .save_file()
                    else {
                        emit(view, "adapter_cancelled", Value::Null);
                        return Ok(());
                    };
                    options["destination"] = json!(path);
                } else {
                    anyhow::ensure!(options["action"] == "compare", "Unknown adapter action");
                }
                settings["script_stage"] = json!("check");
                let check = adaptml::python_workflow::source(&settings)?;
                let helpers = check
                    .rsplit_once("if __name__ == \"__main__\":")
                    .context("Missing check entry point")?
                    .0;
                let package = include_str!("../tools/adaptml/__init__.py");
                let script=format!("{helpers}\n{package}\nADAPTML_PACKAGE={}\n{}\nadapter_operation(SETTINGS,json.loads({}))",serde_json::to_string(package)?,include_str!("../tools/adapter_explorer.py"),serde_json::to_string(&options.to_string())?);
                self.send(
                    view,
                    Command::PythonWorkflow(script),
                    "Reading adapter weights…",
                )?;
            }
            Action::AdapterReceipt {
                model,
                output,
                task,
            } => {
                let stamp = output.join("workflow.json");
                let verified = (|| -> Option<u64> {
                    if stamp.metadata().ok()?.len() > 65536 {
                        return None;
                    }
                    let info: Value = serde_json::from_slice(&std::fs::read(stamp).ok()?).ok()?;
                    if PathBuf::from(info["model"].as_str()?).canonicalize().ok()?
                        != model.canonicalize().ok()?
                        || info["task"].as_str().unwrap_or("text") != task
                    {
                        return None;
                    }
                    let meta = output.join("adapter.safetensors").metadata().ok()?;
                    if !meta.is_file() || meta.len() == 0 {
                        return None;
                    }
                    Some(
                        meta.modified()
                            .ok()?
                            .duration_since(std::time::UNIX_EPOCH)
                            .ok()?
                            .as_millis() as u64,
                    )
                })();
                emit(
                    view,
                    "guide_adapter_receipt",
                    json!({"model":model,"output":output,"task":task,"stamp":verified}),
                );
            }
            Action::DatasetPreview {
                path,
                task,
                id,
                page,
                query,
            } => {
                self.preview_cancel
                    .store(true, std::sync::atomic::Ordering::Relaxed);
                self.preview_cancel = Arc::default();
                let cancel = self.preview_cancel.clone();
                let proxy = self.event_proxy.clone();
                std::thread::spawn(move || {
                    let cancelled = || cancel.load(std::sync::atomic::Ordering::Relaxed);
                    let mut result = adaptml::workflow_example::preview_dataset(
                        &path, &task, page, &query, cancelled,
                    )
                    .unwrap_or_else(|e| json!({"error":e.to_string()}));
                    if !cancelled() {
                        result["path"] = json!(path);
                        result["id"] = json!(id);
                        let _ = proxy.send_event(Signal::DatasetPage(result));
                    }
                });
            }
            Action::DatasetSplit {
                path,
                task,
                options,
                id,
            } => {
                let mut result = adaptml::workflow_example::dataset_split(&path, &task, &options)
                    .unwrap_or_else(|e| json!({"problem":e.to_string()}));
                result["id"] = json!(id);
                emit(view, "python_dataset_split", result);
            }
            Action::BenchmarkSample {
                path,
                index,
                question,
                answer,
                infer,
            } => {
                let mut v =
                    adaptml::workflow_example::benchmark_sample(&path, index, &question, &answer)
                        .unwrap_or_else(|e| json!({"error":e.to_string()}));
                v["index"] = json!(index);
                v["path"] = json!(path);
                v["infer"] = json!(infer);
                emit(view, "python_benchmark_sample", v);
            }
            Action::ExportDataset { path, task } => {
                anyhow::ensure!(path.is_file(), "Select a dataset first");
                let name = format!(
                    "{}-dataset.zip",
                    path.file_stem().unwrap_or_default().to_string_lossy()
                );
                if let Some(out) = rfd::FileDialog::new()
                    .set_file_name(name)
                    .add_filter("Dataset ZIP", &["zip"])
                    .save_file()
                {
                    adaptml::workflow_example::export_dataset(&out, &path, &task)?;
                    self.status(view, &format!("Dataset ZIP: {}", out.display()), false);
                }
            }
            Action::ExampleDataset { path } => {
                let projects = std::env::current_exe()?
                    .with_file_name("projects")
                    .canonicalize()?;
                let path = path.canonicalize()?;
                anyhow::ensure!(path.parent() == Some(&projects), "Select a bundled example");
                if let Some(out) = rfd::FileDialog::new()
                    .set_file_name("dataset.zip")
                    .add_filter("Dataset", &["zip"])
                    .save_file()
                {
                    adaptml::workflow_example::copy_dataset(&path, &out)?;
                    emit(view, "python_path", json!({"field":"dataset","path":out}));
                }
            }
            Action::PythonPath { field, current } => {
                let dialog = rfd::FileDialog::new();
                let path = match field.as_str() {
                    "model" | "adapter" => dialog.pick_folder(),
                    "output" => dialog
                        .set_title("Choose a new run folder")
                        .set_file_name("adapter")
                        .save_file(),
                    "dataset" => {
                        let mut picker =
                            dialog.add_filter("JSONL / ZIP / AML", &["jsonl", "zip", "aml"]);
                        let current = current.as_deref();
                        let directory = current
                            .and_then(|p| if p.is_dir() { Some(p) } else { p.parent() })
                            .filter(|p| p.is_dir())
                            .map(PathBuf::from)
                            .unwrap_or(std::env::current_exe()?.with_file_name("projects"));
                        picker = picker.set_directory(directory);
                        if let Some(name) =
                            current.filter(|p| p.is_file()).and_then(|p| p.file_name())
                        {
                            picker = picker.set_file_name(name.to_string_lossy());
                        }
                        picker.pick_file()
                    }
                    _ => anyhow::bail!("Unknown path field"),
                };
                if let Some(path) = path {
                    emit(
                        view,
                        if field == "dataset" {
                            "python_import"
                        } else {
                            "python_path"
                        },
                        json!({ "field":if field=="adapter" {"output"}else{&field}, "path":path, "adapter":field=="adapter" }),
                    );
                }
            }
            Action::PythonWorkflow {
                operation,
                settings,
                source,
                check_source,
                project_name,
            } => {
                let generate = |stage: &str| {
                    let mut cfg = settings.clone();
                    cfg["script_stage"] = json!(stage);
                    adaptml::python_workflow::source(&cfg)
                };
                match operation.as_str() {
                    "training_output" => {
                        anyhow::ensure!(!self.busy, "Wait for the current operation");
                        let root = PathBuf::from(
                            std::env::var_os("USERPROFILE").context("Home folder missing")?,
                        )
                        .join("Documents/AdaptML/runs");
                        std::fs::create_dir_all(&root)?;
                        let directory = tempfile::Builder::new()
                            .prefix("run-")
                            .tempdir_in(root)?
                            .keep();
                        emit(
                            view,
                            "python_training_output",
                            json!({"path":directory.join("adapter"),"settings":settings}),
                        );
                    }
                    "preview" => emit(
                        view,
                        "python_preview",
                        json!({"source":generate("train")?,"check":generate("check")?,"settings":settings}),
                    ),
                    "project" | "project_as" => {
                        anyhow::ensure!(
                            !self.busy && !source.is_empty() && source.len() <= 2_000_000,
                            "Wait for the current workflow"
                        );
                        let path = if operation == "project" {
                            self.python_project_file.clone()
                        } else {
                            None
                        };
                        if let Some(path) = match path {
                            Some(p) => Some(p),
                            None => {
                                let stem = project_name
                                    .trim()
                                    .replace(['<', '>', ':', '"', '/', '\\', '|', '?', '*'], "_");
                                save_aml_dialog(&format!(
                                    "{}.aml",
                                    if stem.is_empty() { "workflow" } else { &stem }
                                ))?
                            }
                        } {
                            adaptml::workflow_example::save(
                                &path,
                                &settings,
                                &source,
                                &check_source,
                            )?;
                            self.python_project_file = Some(path.clone());
                            self.workspace_file = None;
                            emit(
                                view,
                                "python_project_saved",
                                json!({"name":path.file_stem().unwrap_or_default().to_string_lossy()}),
                            );
                            self.record_recent_project(view, &path);
                            self.status(view, &format!("Saved AML: {}", path.display()), false);
                        }
                    }
                    "run" | "save" => {
                        anyhow::ensure!(
                            !source.is_empty() && source.len() <= 2_000_000,
                            "Invalid script size"
                        );
                        if operation == "run" {
                            self.send(
                                view,
                                Command::PythonWorkflow(source),
                                if settings["script_stage"] == "check" {
                                    "Running check.py…"
                                } else {
                                    "Running workflow.py…"
                                },
                            )?;
                        } else if let Some(path) = rfd::FileDialog::new()
                            .set_file_name(if settings["script_stage"] == "check" {
                                "check.py"
                            } else {
                                "workflow.py"
                            })
                            .save_file()
                        {
                            std::fs::write(path, source)?;
                        }
                    }
                    _ => anyhow::bail!("Unknown Python workflow operation"),
                }
            }
            Action::SaveTrainingLog { text } => {
                anyhow::ensure!(text.len() <= 256 * 1024, "Training log too large");
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("training-log.txt")
                    .add_filter("Text", &["txt"])
                    .save_file()
                {
                    std::fs::write(path, text)?;
                }
            }
            Action::Init => {
                if let Some(prefs) = self.prefs.as_ref() {
                    emit(view, "layout", json!(prefs.layout().unwrap_or_default()));
                    emit(
                        view,
                        "ui_language",
                        json!(prefs.language().unwrap_or_else(|_| "en".into())),
                    );
                    self.prefs_menu(view);
                }
                self.status(view, "No model selected", false);
                emit(
                    view,
                    "startup_library",
                    json!(adaptml::model_runtime::local_models()),
                );
                emit(
                    view,
                    "startup_projects",
                    json!(adaptml::workflow_example::library()?),
                );
                self.send(
                    view,
                    Command::Runtime(json!({"operation":"devices"})),
                    "Detecting compute devices…",
                )?;
            }
            Action::ToolStudio { operation, data } => self.tool_action(view, &operation, data)?,
            Action::Workflow { operation, data } => self.workflow_action(view, &operation, data)?,
            Action::BrowseStartupProject => {
                anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
                let root = std::env::current_exe()?
                    .parent()
                    .context("Application folder unavailable")?
                    .join("projects");
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Open AML project")
                    .set_directory(root)
                    .add_filter("AdaptML project", &["aml"])
                    .pick_file()
                {
                    self.select_startup_project(view, path)?;
                }
            }
            Action::SelectStartupProject { path } => self.select_startup_project(view, path)?,
            Action::ClearStartupProject => {
                anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
                self.startup_project = None;
                self.pending_example = None;
                emit(view, "startup_project", Value::Null);
                self.status(
                    view,
                    "Project selection cleared. Select a model to continue.",
                    false,
                );
            }
            Action::SelectDevice { device } => {
                anyhow::ensure!(
                    !self.busy && !self.loaded,
                    "Select a device before loading the model."
                );
                anyhow::ensure!(
                    self.available_devices.contains(&device),
                    "Requested compute device is unavailable."
                );
                self.selected_device = device;
                self.status(view, "Device selected. Choose a model.", false);
            }
            Action::SelectLocalModel { path } => self.select_startup_model(view, path)?,
            Action::RefreshLocalModels => emit(
                view,
                "startup_library",
                json!(adaptml::model_runtime::local_models()),
            ),
            Action::BrowseStartupModel => {
                anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
                if let Some(path) = rfd::FileDialog::new()
                    .set_title("Open model folder")
                    .set_directory(self.model_dir.parent().unwrap_or(&self.model_dir))
                    .pick_folder()
                {
                    self.select_startup_model(view, path)?;
                }
            }
            Action::DownloadModel { repo } => {
                anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
                anyhow::ensure!(repo.len() <= 200, "Model ID is too long.");
                emit(view, "startup_selection", Value::Null);
                let root = std::env::current_exe()?
                    .parent()
                    .context("Application folder unavailable")?
                    .join("models/huggingface");
                self.send(
                    view,
                    Command::Runtime(json!({"operation":"download","repo":repo,"root":root})),
                    "Connecting to Hugging Face…",
                )?;
            }
            Action::UiLanguage { language } => {
                if let Some(prefs) = self.prefs.as_ref() {
                    prefs.save_language(&language)?;
                }
            }
            Action::SaveLayout { layout } => {
                if let Some(prefs) = self.prefs.as_ref() {
                    prefs.save_layout(&layout)?;
                }
            }
            Action::Draft { prompt } => {
                if let Some(prefs) = self.prefs.as_ref() {
                    prefs.save_draft(&prompt)?;
                }
                self.latest_prompt = Some(prompt);
            }
            Action::OpenRecent { index } => {
                let path = self
                    .prefs
                    .as_ref()
                    .context("Нет SQLite-каталога")?
                    .recent()?
                    .get(index)
                    .cloned()
                    .context("Workspace отсутствует в списке")?;
                self.open_workspace(view, &path, true)?;
            }
            Action::Recover => {
                let path = self
                    .prefs
                    .as_ref()
                    .context("Нет SQLite-каталога")?
                    .recovery_source();
                self.open_workspace(view, &path, false)?;
                self.status(
                    view,
                    "Восстановлен последний завершённый эксперимент",
                    false,
                );
            }
            Action::RestoreDraft => {
                let draft = self
                    .prefs
                    .as_ref()
                    .context("Нет SQLite-каталога")?
                    .draft()?
                    .context("Сохранённого черновика нет")?;
                emit(view, "prompt", json!({"text":draft}));
                self.latest_prompt = Some(draft);
            }
            Action::Window { action } => match action.as_str() {
                "minimize" => window.set_minimized(true),
                "maximize" => window.set_maximized(!window.is_maximized()),
                "close" => {}
                "drag" => {
                    let _ = window.drag_window();
                }
                _ => {}
            },
            Action::Tokenize { prompt, formatted } => {
                self.formatted_tokens = formatted;
                self.tokenize(view, &prompt)?;
            }
            Action::Run {
                slot,
                prompt,
                settings,
                debug,
            } => self.run(view, slot, prompt, settings, debug)?,
            Action::Debug { command } => {
                self.controller.command(&command)?;
                if command != "pause" {
                    emit(view, "debug_running", json!({"active":true}));
                    self.status(view, "Выполняю вычисление…", false);
                }
            }
            Action::Breakpoint {
                layer,
                before,
                condition,
            } => {
                anyhow::ensure!(
                    layer < self.config.as_ref().map_or(24, |c| c.num_hidden_layers),
                    "Слой вне архитектуры"
                );
                let key = (layer, if before { Stage::Input } else { Stage::Output });
                let mut points = self.breakpoints.clone();
                if let Some(condition) = condition {
                    anyhow::ensure!(condition.len() <= 150, "Слишком длинное условие");
                    points.insert(key, condition);
                } else if points.remove(&key).is_none() {
                    points.insert(key, String::new());
                }
                self.controller.set_breakpoints(&points)?;
                self.breakpoints = points;
                let values: Vec<_> = self
                    .breakpoints
                    .iter()
                    .map(|(&(layer, stage), condition)| (layer, stage, condition))
                    .collect();
                emit(view, "breakpoints", json!(values));
            }
            Action::RunToLayer { layer } => {
                anyhow::ensure!(
                    layer < self.config.as_ref().map_or(24, |c| c.num_hidden_layers),
                    "Слой вне архитектуры"
                );
                self.controller.run_to_layer(layer)?;
                emit(view, "debug_running", json!({"active":true}));
                self.status(view, "Выполняю до выбранного слоя…", false);
            }
            Action::DebugEdit { coordinate, value } => {
                self.controller.edit(coordinate, value)?;
                emit(
                    view,
                    "debug_edit",
                    json!({"coordinate":coordinate,"value":value}),
                );
            }
            Action::Example => self.send(view, Command::Example, "Вычисляю пример A/B…")?,
            Action::Cancel => {
                self.cancel.store(true, Ordering::Relaxed);
                if self.controller.active() {
                    self.controller.command("stop")?;
                }
            }
            Action::Choose { slot, position } => {
                if !self.busy && slot < 2 {
                    self.select(view, slot, position);
                }
            }
            Action::SelectInput {
                prompt,
                formatted,
                index,
                start,
                end,
            } => {
                if !self.busy {
                    if let Some(run) = self.runs[self.focus]
                        .as_ref()
                        .filter(|r| r.prompt == prompt)
                    {
                        let config = self.config.as_ref().context("Модель не открыта")?;
                        let shift = engine::user_range(config, &prompt).start;
                        let absolute = if formatted {
                            Some(index)
                        } else {
                            run.input_tokens.iter().position(|t| {
                                t.end > start.saturating_add(shift)
                                    && t.start < end.saturating_add(shift)
                            })
                        };
                        if let Some(index) = absolute {
                            self.select(view, self.focus, Position::Input { index });
                        }
                    }
                }
            }
            Action::Layer { index } => {
                if index < self.config.as_ref().map_or(24, |c| c.num_hidden_layers) {
                    self.layer = index;
                    self.publish(view);
                }
            }
            Action::Projection { baseline } => {
                self.baseline_basis = baseline;
                self.refit_pca();
                self.publish(view);
                self.status(view, "PCA пересчитана для выбранной позиции", false);
            }
            Action::FocusRun { slot } => {
                if !self.busy && slot < 2 && self.runs[slot].is_some() {
                    self.select(view, slot, self.position);
                }
            }
            Action::Lens => self.lens(view)?,
            Action::Attention => {
                let pair = self.context_matches()
                    && self.runs[1].as_ref().is_some_and(|b| match self.position {
                        Position::Input { .. } => true,
                        Position::Decode { index } => b.steps.get(index).is_some(),
                    })
                    && self.runs[0].as_ref().is_some_and(|a| match self.position {
                        Position::Input { .. } => true,
                        Position::Decode { index } => a.steps.get(index).is_some(),
                    });
                let run = self.runs[if pair { 0 } else { self.focus }]
                    .as_ref()
                    .context("Выберите токен прогона")?;
                let position = match self.position {
                    Position::Input { index } => index,
                    Position::Decode { index } => {
                        run.steps.get(index).context("Нет шага")?.context_position
                    }
                };
                let run = run.clone();
                self.send(
                    view,
                    Command::Attention {
                        run,
                        comparison: if pair { self.runs[1].clone() } else { None },
                        layer: self.layer,
                        position,
                        adapter: self.knowledge_adapter(),
                    },
                    "Повторяю выбранную позицию для захвата внимания…",
                )?;
            }
            Action::FirstDifference => {
                if !self.busy {
                    self.first_difference(view);
                }
            }
            Action::Replay => {
                let run = self.runs[self.focus]
                    .as_ref()
                    .context("Нет прогона")?
                    .clone();
                self.send(
                    view,
                    Command::Replay {
                        slot: self.focus,
                        run,
                        adapter: self.knowledge_adapter(),
                    },
                    "Воспроизвожу сохранённые параметры…",
                )?;
            }
            Action::Patch {
                mut settings,
                alpha,
            } => {
                let source = self.runs[0]
                    .as_ref()
                    .context("Сначала запустите A для получения активаций")?;
                let position = match self.position {
                    Position::Input { index } => index,
                    Position::Decode { index } => {
                        source
                            .steps
                            .get(index)
                            .context("В A нет выбранного шага")?
                            .context_position
                    }
                };
                let patch = engine::Engine::patch_from(source, self.layer, position, alpha)?;
                settings.forced = patch.prefix.clone();
                settings.inspect_prompt = true;
                settings.patch = Some(patch);
                let prompt = source.prompt.clone();
                self.run(view, 1, prompt, settings, false)?;
            }
            Action::ForcedComparison { mut settings } => {
                let source = self.runs[0].as_ref().context("Сначала выполните A")?;
                settings.forced = source.steps.iter().map(|s| s.id).collect();
                anyhow::ensure!(!settings.forced.is_empty(), "В A нет выходных токенов");
                settings.max_tokens = settings.forced.len();
                settings.inspect_prompt = true;
                let prompt = source.prompt.clone();
                self.run(view, 1, prompt, settings, false)?;
            }
            Action::OpenModel => {
                anyhow::ensure!(!self.busy, "Wait for the current operation to finish.");
                emit(view, "model_picker", Value::Null);
                emit(
                    view,
                    "startup_library",
                    json!(adaptml::model_runtime::local_models()),
                );
            }
            Action::OpenSmallModel => self.open_model(view, crate::small_model_dir())?,
            Action::OpenWeights => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Safetensors", &["safetensors"])
                    .pick_file()
                {
                    self.catalog = Some(Catalog::open(&path)?);
                    self.weight_file = path;
                    self.send_catalog(view);
                    emit(view, "tab", json!({"name":"tensors"}));
                }
            }
            Action::ReadTensor { key } => {
                let data = self
                    .catalog
                    .as_ref()
                    .context("Нет каталога тензоров")?
                    .sample(&key)?;
                emit(view, "sample", json!({"key":key,"data":data}));
            }
            Action::OpenPrompt => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Текст", &["txt", "md"])
                    .pick_file()
                {
                    anyhow::ensure!(path.metadata()?.len() <= 65536, "Файл промпта больше 64 КБ");
                    let text = std::fs::read_to_string(path)?;
                    self.tokenize(view, &text)?;
                    emit(view, "prompt", json!({"text":text}));
                }
            }
            Action::SavePrompt { prompt } => {
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("prompt.txt")
                    .save_file()
                {
                    std::fs::write(path, prompt)?;
                    self.status(view, "Промпт сохранён", false);
                }
            }
            Action::OpenRuns => {
                anyhow::ensure!(!self.busy, "Завершите текущий прогон");
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Проекты AdaptML", &["aml"])
                    .pick_file()
                {
                    self.open_workspace(view, &path, true)?;
                }
            }
            Action::SaveRuns { prompt, current } => {
                let path = if current {
                    self.workspace_file.clone()
                } else {
                    None
                };
                if let Some(path) = match path {
                    Some(p) => Some(p),
                    None => save_aml_dialog("experiment.aml")?,
                } {
                    adaptml::workspace::save_project(
                        &path,
                        &self.runs,
                        self.basis.as_ref(),
                        self.baseline_basis,
                        &prompt,
                        &self.branches,
                        self.knowledge.as_ref(),
                    )?;
                    self.workspace_file = Some(path.clone());
                    if let Some(prefs) = &self.prefs {
                        prefs.mark_workspace(&path)?;
                    }
                    self.prefs_menu(view);
                    self.status(view, "Проект .aml сохранён", false);
                }
            }
            Action::NewWorkspace { name } => {
                anyhow::ensure!(
                    !self.busy && self.loaded,
                    "Дождитесь загрузки модели или окончания прогона"
                );
                let name = name.trim();
                anyhow::ensure!(
                    !name.is_empty() && name.chars().count() <= 90,
                    "Укажите имя проекта до 90 символов"
                );
                self.python_project_file = None;
                self.workspace_file = None;

                self.tool_session = None;
                self.workflow_runs.clear();
                self.tool_import = None;
                self.runs = [None, None];
                self.branches.clear();
                self.branch_origin = [None, None];
                self.pending_branch = None;
                self.lens = [vec![], vec![]];
                self.basis = None;
                self.focus = 0;
                self.knowledge = None;
                self.home_pending = None;
                emit(view, "home_trace", Value::Null);
                self.knowledge_index = None;
                self.pending_pair = None;
                self.latest_prompt = None;
                emit(view, "prompt", json!({"text":""}));
                self.publish(view);
                self.publish_knowledge(view);
                emit(view, "python_project_new", json!({"name":name}));
                self.status(view, "Новое рабочее пространство", false);
            }
            Action::Fork { name } => {
                anyhow::ensure!(!self.busy, "Завершите текущий прогон");
                let name = name.trim();
                anyhow::ensure!(
                    !name.is_empty() && name.len() <= 96,
                    "Укажите имя до 96 байт"
                );
                let run = self.runs[self.focus]
                    .as_ref()
                    .context("Выберите исходный прогон")?;
                workspace::check_archive(&self.branches, run)?;
                let id = self.next_branch_id()?;
                let parent = self.branch_origin[self.focus];
                self.branches.push(Branch {
                    id,
                    parent,
                    name: name.to_owned(),
                    run: run.clone(),
                });
                self.pending_branch = Some(id);
                emit(view, "prompt", json!({"text":run.prompt}));
                self.tokenize(view, &run.prompt)?;
                emit(view, "settings", json!(run.settings));
                self.publish(view);
                self.status(
                    view,
                    "Ветка сохранена. Следующий B станет дочерним прогоном.",
                    false,
                );
                self.backup();
            }
            Action::Checkout { id } => {
                anyhow::ensure!(!self.busy, "Завершите текущий прогон");
                let branch = self
                    .branches
                    .iter()
                    .find(|b| b.id == id)
                    .context("Ветка отсутствует")?;
                emit(view, "prompt", json!({"text":branch.run.prompt}));
                self.tokenize(view, &branch.run.prompt)?;
                emit(view, "settings", json!(branch.run.settings));
                self.runs[1] = Some(branch.run.clone());
                self.branch_origin[1] = Some(id);
                self.pending_branch = None;
                self.focus = 1;
                self.position = Position::Decode { index: 0 };
                self.refit_pca();
                self.select(view, 1, Position::Decode { index: 0 });
                self.status(
                    view,
                    "Ветка открыта в B. Исходный B можно заранее добавить в архив.",
                    false,
                );
            }
            Action::ExportVector => {
                let run = self.runs[self.focus]
                    .as_ref()
                    .context("Выберите прогон с вектором")?;
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("qwen_control_vector.safetensors")
                    .save_file()
                {
                    engine::export_vector(run, &path)?;
                    self.status(view, "Контрольный вектор экспортирован", false);
                }
            }
            Action::Fit {
                name,
                layer,
                plus,
                minus,
            } => {
                validate_name(&name)?;
                self.send(
                    view,
                    Command::Fit {
                        name,
                        layer,
                        plus,
                        minus,
                    },
                    "Вычисляю контрастный вектор…",
                )?;
            }
            Action::Fix {
                name,
                layer,
                good,
                settings,
            } => {
                validate_name(&name)?;
                let run = self.runs[self.focus]
                    .as_ref()
                    .context("Выберите исходный прогон")?;
                let (prompt, bad) = (run.prompt.clone(), run.text.clone());
                self.send(
                    view,
                    Command::Fix {
                        name,
                        prompt: prompt.clone(),
                        bad,
                        good,
                        layer,
                    },
                    "Вычисляю направление Quick Fix…",
                )?;
                self.pending_fix = Some((prompt, settings));
            }
            Action::Scan { text, layer } => self.send(
                view,
                Command::Scan { text, layer },
                "Сканирую оценки концептов…",
            )?,
            Action::PreviewScript { text } => {
                let result = (|| -> Result<Value> {
                    let plan = adaptml::script::Plan::parse(&text)?;
                    let config = self
                        .config
                        .as_ref()
                        .context("Load a research model first.")?;
                    plan.validate_target(config.vocab_size, config.num_hidden_layers)?;
                    let tokenizer = engine::read_tokenizer(&self.model_dir)?;
                    let piece = tokenizer
                        .decode(&[plan.target_id], false)
                        .map_err(|e| anyhow::anyhow!("{e}"))?;
                    Ok(json!({"text":text,"id":plan.target_id,"piece":piece,"valid":true}))
                })();
                emit(
                    view,
                    "script_preview",
                    result.unwrap_or_else(
                        |e| json!({"text":text,"valid":false,"error":format!("{e:#}")}),
                    ),
                );
            }
            Action::ExecuteScript { text } => {
                let plan = adaptml::script::Plan::parse(&text)?;
                let donor = matches!(&plan.mode, adaptml::script::Mode::Patch { .. })
                    .then(|| self.runs[0].clone())
                    .flatten();
                self.send(
                    view,
                    Command::Script { plan, donor },
                    "Запускаю расчёты сценария…",
                )?;
            }
            Action::OpenScript => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Эксперимент JSON", &["json"])
                    .pick_file()
                {
                    anyhow::ensure!(
                        path.metadata()?.len() <= 65536,
                        "Сценарий должен быть не больше 64 КБ"
                    );
                    let text = std::fs::read_to_string(path)?;
                    adaptml::script::Plan::parse(&text)?;
                    emit(view, "script_source", json!(text));
                }
            }
            Action::ExportScript => {
                let report = self
                    .script_report
                    .as_ref()
                    .context("Сначала выполните сценарий")?;
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("adaptml-sweep.json")
                    .save_file()
                {
                    std::fs::write(path, serde_json::to_vec_pretty(report)?)?;
                    self.status(view, "Отчёт сценария сохранён", false);
                }
            }
            Action::KnowledgeOpen => {
                emit(view, "knowledge_open", Value::Null);
                self.publish_knowledge(view);
            }
            Action::KnowledgeNew => {
                anyhow::ensure!(!self.busy, "Завершите текущий расчёт");
                self.workflow_runs.clear();
                self.knowledge = Some(Knowledge::default());
                self.home_pending = None;
                emit(view, "home_trace", Value::Null);
                self.knowledge_index = None;
                self.pending_pair = None;
                self.publish_knowledge(view);
                self.backup();
            }
            Action::KnowledgeTemplate => self.send(
                view,
                Command::KnowledgeTemplate,
                "Открываю учебный PDF и датасет…",
            )?,
            Action::RoutingTemplate => self.send(
                view,
                Command::RoutingTemplate,
                "Открываю датасет маршрутизации…",
            )?,
            Action::VacuumTemplate => self.send(
                view,
                Command::VacuumTemplate,
                "Открываю инструкцию AeroMini и вопросы…",
            )?,
            Action::OpenQwenModel => self.open_model(view, crate::model_dir())?,
            Action::HomeTemplate => {
                anyhow::ensure!(!self.busy, "Завершите текущий расчёт");
                self.event(
                    view,
                    WorkerEvent::KnowledgeTemplate(Box::new(Knowledge::smart_home())),
                )?;
            }
            Action::HomePreview { text } => {
                anyhow::ensure!(!self.busy, "Завершите текущий расчёт");
                let state = self
                    .knowledge()?
                    .home
                    .clone()
                    .context("Откройте пример умного дома")?;
                self.home_pending = None;
                self.publish_knowledge(view);
                emit(view, "home_trace", Value::Null);
                self.send(
                    view,
                    Command::HomePreview { state, text },
                    "Разбираю команду в Python…",
                )?;
            }
            Action::HomeExecute => {
                anyhow::ensure!(!self.busy, "Завершите текущий расчёт");
                let state = self
                    .knowledge()?
                    .home
                    .clone()
                    .context("Откройте пример умного дома")?;
                let call = self
                    .home_pending
                    .clone()
                    .context("Сначала разберите команду")?;
                self.send(
                    view,
                    Command::HomeExecute { state, call },
                    "Выполняю один вызов Python…",
                )?;
            }
            Action::HomeReset => {
                anyhow::ensure!(!self.busy, "Завершите текущий расчёт");
                self.tool_session = None;
                let project = self
                    .knowledge
                    .as_mut()
                    .filter(|p| p.home.is_some())
                    .context("Откройте пример умного дома")?;
                project.home = Some(home::State::default());
                self.home_pending = None;
                self.publish_knowledge(view);
                emit(view, "home_trace", Value::Null);
                self.backup();
            }
            Action::KnowledgeGoal { name, goal } => {
                anyhow::ensure!(
                    !self.busy
                        && !name.trim().is_empty()
                        && name.len() <= 180
                        && goal.len() <= 1800,
                    "Проверьте имя и цель проекта"
                );
                let project = self
                    .knowledge
                    .as_mut()
                    .context("Создайте Knowledge project")?;
                project.name = name.trim().into();
                project.goal = goal.trim().into();
                self.publish_knowledge(view);
                self.backup();
            }
            Action::KnowledgeImport => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Документы", &["pdf", "txt", "md", "json", "jsonl", "csv"])
                    .pick_file()
                {
                    self.send(
                        view,
                        Command::KnowledgeImport(path),
                        "Извлекаю текст документа…",
                    )?;
                }
            }
            Action::KnowledgePage { sha256, page } => {
                let doc = self
                    .knowledge()?
                    .documents
                    .iter()
                    .find(|d| d.sha256 == sha256)
                    .context("Документ отсутствует")?;
                let source = doc
                    .pages
                    .iter()
                    .find(|p| p.number == page)
                    .context("Страница отсутствует")?;
                emit(
                    view,
                    "knowledge_page",
                    json!({"page":source,"name":doc.name,"sha256":doc.sha256,"count":doc.pages.len()}),
                );
            }
            Action::KnowledgeOriginal { sha256 } => {
                let doc = self
                    .knowledge()?
                    .documents
                    .iter()
                    .find(|d| d.sha256 == sha256)
                    .context("Документ отсутствует")?;
                if let Some(path) = rfd::FileDialog::new().set_file_name(&doc.name).save_file() {
                    std::fs::write(path, &doc.original)?;
                    self.status(view, "Исходный документ сохранён", false);
                }
            }
            Action::KnowledgeDataset => {
                let data = self
                    .knowledge()?
                    .dataset
                    .as_ref()
                    .map(Dataset::jsonl)
                    .transpose()?
                    .unwrap_or_default();
                emit(view, "knowledge_dataset", json!(data));
            }
            Action::KnowledgeImportDataset => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("JSON Lines", &["jsonl"])
                    .pick_file()
                {
                    anyhow::ensure!(
                        path.metadata()?.len() <= 1_500_000,
                        "Датасет превышает 1,5 МБ"
                    );
                    self.action(
                        view,
                        window,
                        Action::KnowledgeSetDataset {
                            text: std::fs::read_to_string(path)?,
                        },
                    )?;
                }
            }
            Action::KnowledgeSetDataset { text } => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                let dataset = Dataset::parse_jsonl(&text)?;
                let project = self
                    .knowledge
                    .as_mut()
                    .context("Создайте Knowledge project")?;
                if !project.documents.is_empty() {
                    project.validate_references(&dataset)?;
                }
                project.dataset = Some(dataset);
                project.report = None;
                self.publish_knowledge(view);
                self.backup();
                self.status(
                    view,
                    "Датасет сохранён. Группы и дубликаты проверены.",
                    false,
                );
            }
            Action::KnowledgeExportDataset => {
                let data = self
                    .knowledge()?
                    .dataset
                    .as_ref()
                    .context("Датасет отсутствует")?;
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("dataset.jsonl")
                    .save_file()
                {
                    std::fs::write(path, data.jsonl()?)?;
                }
            }
            Action::KnowledgeRetrieval { settings } => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                settings.validate()?;
                let project = self
                    .knowledge
                    .as_mut()
                    .context("Создайте Knowledge project")?;
                project.retrieval = settings;
                project.report = None;
                self.pending_pair = None;
                self.knowledge_index = None;
                self.publish_knowledge(view);
                self.backup();
            }
            Action::KnowledgeIndex => {
                let project = Box::new(self.knowledge()?.clone());
                self.send(view, Command::KnowledgeIndex(project), "Строю индекс BM25…")?;
            }
            Action::KnowledgeCompare { question, mode } => {
                let project = Box::new(self.knowledge()?.clone());
                self.send(
                    view,
                    Command::KnowledgeCompare {
                        project,
                        question,
                        mode,
                    },
                    "Запускаю реальные ответы A/B…",
                )?;
            }
            Action::KnowledgeInspect => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                anyhow::ensure!(self.pending_pair.is_some(), "Сначала выполните сравнение");
                let mut archive = self.branches.clone();
                for (slot, run) in self.runs.iter().enumerate() {
                    if let Some(run) = run.as_ref().filter(|_| self.branch_origin[slot].is_none()) {
                        workspace::check_archive(&archive, run)?;
                        let id = archive
                            .last()
                            .map_or(0, |branch| branch.id)
                            .checked_add(1)
                            .context("Исчерпаны номера веток")?;
                        archive.push(Branch {
                            id,
                            parent: None,
                            name: format!(
                                "Предыдущий прогон {}",
                                if slot == 0 { "A" } else { "B" }
                            ),
                            run: run.clone(),
                        });
                    }
                }
                let pair = self
                    .pending_pair
                    .take()
                    .context("Сначала выполните сравнение")?;
                let prompt = pair.baseline.prompt.clone();
                self.branches = archive;
                self.runs = [Some(pair.baseline), Some(pair.candidate)];
                self.branch_origin = [None, None];
                self.pending_branch = None;
                self.focus = 0;
                self.position = Position::Decode { index: 0 };
                self.refit_pca();
                emit(view, "prompt", json!({"text":prompt}));
                self.tokenize(view, &prompt)?;
                self.select(view, 0, Position::Decode { index: 0 });
                self.publish_knowledge(view);
                self.backup();
                emit(view, "knowledge_research", Value::Null);
                self.status(view, "Прогоны открыты в исследовательском режиме", false);
            }
            Action::KnowledgeEvaluate { split } => {
                let project = Box::new(self.knowledge()?.clone());
                self.send(
                    view,
                    Command::KnowledgeEval { project, split },
                    "Оцениваю конфигурации модели…",
                )?;
            }
            Action::KnowledgeTrain { config } => {
                let project = Box::new(self.knowledge()?.clone());
                self.send(
                    view,
                    Command::KnowledgeTrain { project, config },
                    "Готовлю замороженные активации модели…",
                )?;
            }
            Action::KnowledgeImportAdapter => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("AdaptML LoRA", &["safetensors"])
                    .pick_file()
                {
                    anyhow::ensure!(
                        path.metadata()?.len() <= 128 * 1024 * 1024,
                        "Адаптер превышает 128 МБ"
                    );
                    let adapter = Adapter::from_bytes(&std::fs::read(path)?)?;
                    let (weights, tokenizer) =
                        self.identity.as_ref().context("Сначала откройте модель")?;
                    anyhow::ensure!(
                        &adapter.weights == weights && &adapter.tokenizer == tokenizer,
                        "Адаптер относится к другой модели"
                    );
                    self.event(view, WorkerEvent::KnowledgeAdapter(Box::new(adapter)))?;
                }
            }
            Action::KnowledgeExportAdapter => {
                let adapter = self
                    .knowledge()?
                    .adapter
                    .as_ref()
                    .context("В проекте нет LoRA")?;
                if let Some(path) = rfd::FileDialog::new()
                    .set_file_name("adapter.safetensors")
                    .save_file()
                {
                    std::fs::write(path, adapter.bytes()?)?;
                    self.status(view, "Адаптер сохранён", false);
                }
            }
            Action::KnowledgeExportGguf => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                let project = self.knowledge()?;
                anyhow::ensure!(project.adapter.is_some(), "Сначала обучите LoRA");
                let (weights, tokenizer) =
                    self.identity.as_ref().context("Сначала откройте модель")?;
                anyhow::ensure!(
                    adaptml::gguf_export::available(weights, tokenizer, &self.model_dir),
                    "Для этой модели нет проверенного шаблона GGUF"
                );
                let name = self
                    .model_dir
                    .file_name()
                    .unwrap_or_default()
                    .to_string_lossy();
                if let Some(output) = rfd::FileDialog::new()
                    .set_file_name(format!("{name}-Edited-F16.gguf"))
                    .add_filter("GGUF для LM Studio", &["gguf"])
                    .save_file()
                {
                    self.send(
                        view,
                        Command::KnowledgeExportGguf {
                            project: Box::new(project.clone()),
                            directory: self.model_dir.clone(),
                            output,
                        },
                        "Объединяю обученные модули и записываю GGUF…",
                    )?;
                }
            }
            Action::KnowledgeExport => {
                anyhow::ensure!(!self.busy, "Дождитесь текущего расчёта");
                let project = self.knowledge()?;
                if let Some(path) = save_aml_dialog("adaptml-portable.aml")? {
                    workspace::save_project(
                        &path,
                        &[None, None],
                        None,
                        false,
                        "",
                        &[],
                        Some(project),
                    )?;
                    self.status(view, "Переносимый проект создан", false);
                }
            }
        }
        Ok(())
    }
}

fn user_project_file(path: &std::path::Path) -> Option<PathBuf> {
    let path = path.canonicalize().ok()?;
    let templates = std::env::current_exe().ok()?.with_file_name("projects");
    if templates
        .canonicalize()
        .is_ok_and(|dir| path.starts_with(dir))
        || !path.extension()?.eq_ignore_ascii_case("aml")
    {
        return None;
    }
    Some(path)
}

fn save_aml_dialog(name: &str) -> Result<Option<PathBuf>> {
    let path = rfd::FileDialog::new()
        .set_file_name(name)
        .add_filter("Проект AdaptML", &["aml"])
        .save_file();
    if let Some(path) = &path {
        anyhow::ensure!(
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("aml")),
            "Сохраните проект с расширением .aml"
        );
    }
    Ok(path)
}

fn validate_name(s: &str) -> Result<()> {
    anyhow::ensure!(
        !s.trim().is_empty() && s.len() <= 96 && !BUILTINS.iter().any(|b| b.0 == s),
        "Укажите новое имя до 96 байт"
    );
    Ok(())
}

fn emit(view: &WebView, event: &str, data: Value) {
    let payload = json!({"event":event,"data":data}).to_string();
    if let Ok(quoted) = serde_json::to_string(&payload) {
        let _ = view.evaluate_script(&format!("window.receive?.(JSON.parse({quoted}));"));
    }
}

pub fn launch() -> Result<()> {
    #[cfg(windows)]
    if std::env::var_os("WEBVIEW2_USER_DATA_FOLDER").is_none() {
        if let Some(local) = std::env::var_os("LOCALAPPDATA") {
            std::env::set_var(
                "WEBVIEW2_USER_DATA_FOLDER",
                PathBuf::from(local).join("AdaptML/WebView2"),
            );
        }
    }
    let event_loop = EventLoopBuilder::<Signal>::with_user_event().build();
    let window = WindowBuilder::new()
        .with_title("AdaptML")
        .with_window_icon(Some(tao::window::Icon::from_rgba(
            include_bytes!("../assets/adaptml-icon.rgba").to_vec(),
            64,
            64,
        )?))
        .with_decorations(false)
        .with_inner_size(LogicalSize::new(1152.0, 744.0))
        .with_min_inner_size(LogicalSize::new(960.0, 650.0))
        .build(&event_loop)?;
    let proxy = event_loop.create_proxy();
    let browser_proxy = proxy.clone();
    let html = include_str!("../ui/index.html")
        .replace("/*STYLE*/", include_str!("../ui/app.css"))
        .replace(
            "/*SCRIPT*/",
            &format!(
                "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}",
                include_str!("../ui/i18n.js"),
                include_str!("../ui/plot.js"),
                include_str!("../ui/app.js"),
                include_str!("../ui/knowledge.js"),
                include_str!("../ui/tools.js"),
                include_str!("../ui/workflows.js"),
                include_str!("../ui/guide.js"),
                include_str!("../ui/adapter.js")
            ),
        );
    let view = WebViewBuilder::new()
        .with_html(html)
        .with_background_color((255, 255, 255, 255))
        .with_hotkeys_zoom(false)
        .with_browser_accelerator_keys(false)
        .with_navigation_handler(|url| url == "about:blank" || url.starts_with("data:text/html"))
        .with_ipc_handler(move |message| {
            if message.body().len() <= 1_000_000 {
                let _ = browser_proxy.send_event(Signal::Action(message.body().to_owned()));
            }
        })
        .build(&window)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let controller = Arc::new(Controller::default());
    controller.set_breakpoints(&BTreeMap::from([((14, Stage::Output), String::new())]))?;
    let backup_proxy = proxy.clone();
    let tx = worker::start(cancel.clone(), controller.clone(), move |event| {
        let _ = proxy.send_event(Signal::Worker(event));
    });
    let mut state = State::new(tx, cancel, controller, backup_proxy);
    event_loop.run(move |event, _, control| {
        *control = ControlFlow::Wait;
        match event {
            Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => *control = ControlFlow::Exit,
            Event::UserEvent(Signal::Action(message)) => {
                match serde_json::from_str::<Action>(&message) {
                    Ok(Action::Window { action }) if action == "close" => {
                        *control = ControlFlow::Exit;
                    }
                    Ok(action) => {
                        if let Err(error) = state.action(&view, &window, action) {
                            state.status(&view, &format!("{error:#}"), true);
                        }
                    }
                    Err(error) => state.status(
                        &view,
                        &format!("Не удалось прочитать команду: {error}"),
                        true,
                    ),
                }
            }
            Event::UserEvent(Signal::Worker(event)) => {
                if let Err(error) = state.event(&view, event) {
                    state.status(&view, &format!("{error:#}"), true);
                }
            }
            Event::UserEvent(Signal::DatasetPage(result))=>emit(&view,"python_dataset_preview",result),
            Event::UserEvent(Signal::Backup(result))=>{
                state.backup_active=false;
                if let Err(error)=result{
                    emit(&view,"notice",json!({"message":format!("Не удалось сохранить копию восстановления: {error:#}")}));
                }else{state.prefs_menu(&view);}
                if std::mem::take(&mut state.backup_again){state.backup();}
            }
            _ => {}
        }
    })
}
