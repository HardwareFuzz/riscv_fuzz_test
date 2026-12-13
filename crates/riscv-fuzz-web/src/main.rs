use std::{
    collections::{BTreeMap, HashMap, HashSet},
    ffi::OsStr,
    net::{IpAddr, SocketAddr},
    path::{Component, Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json, Router,
    extract::{Path as AxumPath, Query, Request, State},
    http::{Method, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use clap::Parser;
use riscv_fuzz_config::{
    DiffRunConfig, DiffSpikeRunConfig, ReplayRunConfig, RunKind, parse_diff_run_config,
    parse_diff_spike_run_config, parse_replay_run_config, validate_diff_run_config,
    validate_diff_spike_run_config, validate_replay_run_config,
};
use riscv_fuzz_plugin_api::{
    CoverageMode, FloatExtension, ISABase, IsaExecutionProfile, PluginDoctorReport,
    PluginDoctorStatus,
};
use riscv_fuzz_plugin_manager::{PluginManager, RegisteredPlugin};
use riscv_fuzz_test::runtime as cli_runtime;
use riscv_fuzz_testcase_engine::testcase::{
    GeneratedTestCase, HartConfig, LrScExecutionConfig, StoreConditionalScenario, TestCaseConfig,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::{
    fs,
    net::TcpListener,
    sync::{Mutex, RwLock},
    task::JoinHandle,
    time::{Duration, sleep},
};
use tower_http::{
    cors::CorsLayer,
    services::{ServeDir, ServeFile},
};

const MAX_EVENTS_PER_JOB: usize = 5_000;
const MAX_ARTIFACT_ENTRIES: usize = 2_000;
const SUMMARY_INLINE_PROBE_LIST_LIMIT: usize = 64;
const SERVICE_PASSWORD_HEADER: &str = "x-riscv-fuzz-password";

#[derive(Debug, Parser)]
#[command(about = "Run the RISC-V fuzz web backend and serve a built frontend")]
struct Args {
    /// Socket address for the Axum server.
    #[arg(long, default_value = "0.0.0.0:8333")]
    bind: SocketAddr,

    /// TOML file storing web service settings such as bind address and password.
    #[arg(long)]
    service_config: Option<PathBuf>,

    /// Directory containing the built frontend.
    #[arg(long, default_value = "frontend/dist")]
    frontend_dist: PathBuf,

    /// Directory used for web-created fuzz run artifacts.
    #[arg(long, default_value = "temp/web-runs")]
    run_root: PathBuf,

    /// Repository/workspace root used when locating seed experiment templates.
    #[arg(long, default_value = ".")]
    workspace_root: PathBuf,
}

#[tokio::main]
async fn main() -> Result<(), WebError> {
    let args = Args::parse();
    fs::create_dir_all(&args.run_root).await?;
    let service_config = ServiceConfigStore::new(
        args.service_config
            .clone()
            .unwrap_or_else(|| args.run_root.join("service.toml")),
    );
    let service_settings = load_or_seed_service_settings(&service_config, args.bind).await?;
    let bind = service_settings.socket_addr();
    let config_store = ConfigStore::new(
        args.run_root.join("configs"),
        args.workspace_root.join("configs/experiments"),
    );
    fs::create_dir_all(&config_store.user_dir).await?;

    let state = Arc::new(AppState {
        jobs: RwLock::new(HashMap::new()),
        handles: Mutex::new(HashMap::new()),
        next_job_id: AtomicU64::new(1),
        active_bind: bind,
        run_root: args.run_root,
        service_config,
        service_settings: RwLock::new(service_settings),
        config_store,
    });
    let app = build_router(state, args.frontend_dist);

    let listener = TcpListener::bind(bind).await?;
    println!("riscv-fuzz web server listening on http://{}", bind);
    axum::serve(listener, app).await?;
    Ok(())
}

fn build_router(state: Arc<AppState>, frontend_dist: PathBuf) -> Router {
    let static_service = ServeDir::new(&frontend_dist)
        .not_found_service(ServeFile::new(frontend_dist.join("index.html")));
    let public_api = Router::new()
        .route("/health", get(health))
        .route("/service/bootstrap", get(get_service_bootstrap));
    let protected_api = Router::new()
        .route(
            "/service/settings",
            get(get_service_settings).put(update_service_settings),
        )
        .route("/plugins", get(plugins))
        .route("/configs", get(list_configs).post(create_config))
        .route("/configs/validate", post(validate_config))
        .route(
            "/configs/{config_id}",
            get(get_config).put(update_config).delete(delete_config),
        )
        .route("/jobs", get(list_jobs))
        .route("/jobs/summary", get(list_job_summaries))
        .route("/jobs/diff", post(create_diff_job))
        .route("/jobs/diff-spike", post(create_diff_spike_job))
        .route("/jobs/replay", post(create_replay_job))
        .route("/jobs/{job_id}", get(get_job))
        .route("/jobs/{job_id}/result", get(get_job_result))
        .route("/jobs/{job_id}/result-summary", get(get_job_result_summary))
        .route("/jobs/{job_id}/result-section", get(get_job_result_section))
        .route(
            "/jobs/{job_id}/execution-report",
            get(get_job_execution_report),
        )
        .route("/jobs/{job_id}/replay", post(create_job_replay))
        .route("/jobs/{job_id}/cancel", post(cancel_job))
        .route("/jobs/{job_id}/timeline", post(create_job_timeline))
        .route_layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            require_api_password,
        ));

    Router::new()
        .nest("/api", public_api.merge(protected_api))
        .fallback_service(static_service)
        .layer(CorsLayer::permissive())
        .with_state(state)
}

struct AppState {
    jobs: RwLock<HashMap<String, JobRecord>>,
    handles: Mutex<HashMap<String, JoinHandle<()>>>,
    next_job_id: AtomicU64,
    active_bind: SocketAddr,
    run_root: PathBuf,
    service_config: ServiceConfigStore,
    service_settings: RwLock<StoredServiceSettings>,
    config_store: ConfigStore,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum JobStatus {
    Queued,
    Running,
    Passed,
    Failed,
    Cancelled,
}

impl JobStatus {
    fn is_terminal(self) -> bool {
        matches!(self, Self::Passed | Self::Failed | Self::Cancelled)
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum JobEventStream {
    System,
}

#[derive(Debug, Clone, Serialize)]
struct JobEvent {
    timestamp_ms: u128,
    stream: JobEventStream,
    line: String,
}

#[derive(Debug, Clone, Serialize)]
struct JobRecord {
    id: String,
    kind: String,
    status: JobStatus,
    created_at_ms: u128,
    updated_at_ms: u128,
    started_at_ms: Option<u128>,
    finished_at_ms: Option<u128>,
    job_home: PathBuf,
    run_root: Option<PathBuf>,
    artifact_root: Option<PathBuf>,
    output_file: Option<PathBuf>,
    command: Vec<String>,
    message: Option<String>,
    exit_code: Option<i32>,
    request: serde_json::Value,
    events: Vec<JobEvent>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreateDiffJobRequest {
    config: DiffRunConfig,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreateDiffSpikeJobRequest {
    config: DiffSpikeRunConfig,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreateReplayJobRequest {
    config: ReplayRunConfig,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreateReplayFromResultRequest {
    candidate_id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", content = "config", rename_all = "kebab-case")]
enum RunConfigDocument {
    Diff(DiffRunConfig),
    DiffSpike(DiffSpikeRunConfig),
    Replay(ReplayRunConfig),
}

#[derive(Debug, Clone)]
struct ConfigStore {
    user_dir: PathBuf,
    template_seed_dir: PathBuf,
}

#[derive(Debug, Clone)]
struct ServiceConfigStore {
    path: PathBuf,
}

const fn legacy_cores_concurrency() -> usize {
    1
}

const fn legacy_cores_execution_timeout_seconds() -> u64 {
    30
}

impl ConfigStore {
    fn new(user_dir: PathBuf, template_seed_dir: PathBuf) -> Self {
        Self {
            user_dir,
            template_seed_dir,
        }
    }
}

impl ServiceConfigStore {
    fn new(path: PathBuf) -> Self {
        Self { path }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredServiceSettings {
    bind_ip: IpAddr,
    bind_port: u16,
    #[serde(default)]
    password: Option<String>,
}

impl StoredServiceSettings {
    fn from_bind(bind: SocketAddr) -> Self {
        Self {
            bind_ip: bind.ip(),
            bind_port: bind.port(),
            password: None,
        }
    }

    fn socket_addr(&self) -> SocketAddr {
        SocketAddr::new(self.bind_ip, self.bind_port)
    }

    fn password_enabled(&self) -> bool {
        self.password
            .as_deref()
            .map(str::trim)
            .is_some_and(|value| !value.is_empty())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredConfigRecord {
    id: String,
    name: String,
    #[serde(default)]
    description: Option<String>,
    created_at_ms: u128,
    updated_at_ms: u128,
    config: RunConfigDocument,
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyStoredConfigRecord {
    id: String,
    name: String,
    #[serde(default)]
    description: Option<String>,
    created_at_ms: u128,
    updated_at_ms: u128,
    experiment: LegacyExperimentConfig,
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyExperimentConfig {
    #[serde(default)]
    testcase_config: riscv_fuzz_testcase_engine::testcase::TestCaseConfig,
    #[serde(default)]
    runner: LegacyRunnerConfig,
    #[serde(default)]
    reporting: riscv_fuzz_config::ReportingConfig,
    #[serde(default)]
    cores: LegacyCoresConfig,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LegacyRunnerConfig {
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    replay: Option<riscv_fuzz_config::ReplayConfig>,
    #[serde(default)]
    diff: Option<riscv_fuzz_config::DiffConfig>,
    #[serde(default)]
    diff_spike: Option<riscv_fuzz_config::DiffSpikeConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyCoresConfig {
    #[serde(default)]
    selected: Vec<String>,
    #[serde(default = "legacy_cores_concurrency")]
    concurrency: usize,
    #[serde(default = "legacy_cores_execution_timeout_seconds")]
    execution_timeout_seconds: u64,
}

impl Default for LegacyCoresConfig {
    fn default() -> Self {
        Self {
            selected: Vec::new(),
            concurrency: legacy_cores_concurrency(),
            execution_timeout_seconds: legacy_cores_execution_timeout_seconds(),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
struct WebConfigRecord {
    id: String,
    name: String,
    description: Option<String>,
    created_at_ms: u128,
    updated_at_ms: u128,
    config: RunConfigDocument,
}

#[derive(Debug, Serialize)]
struct DraftTemplatesResponse {
    diff: DiffRunConfig,
    diff_spike: DiffSpikeRunConfig,
    replay: ReplayRunConfig,
}

#[derive(Debug, Serialize)]
struct ConfigListResponse {
    draft_templates: DraftTemplatesResponse,
    configs: Vec<WebConfigRecord>,
}

const WEB_DEFAULT_DIFF_CASES: usize = 5;
const WEB_DEFAULT_DIFF_REDUCTION_ROUNDS: usize = 5;
const WEB_DEFAULT_DIFF_HISTORY_MIN_TEST_INSTRUCTIONS: usize = 50;
const WEB_DEFAULT_TARGET_CONCURRENCY: usize = 30;
const WEB_DEFAULT_EXECUTION_TIMEOUT_SECONDS: u64 = 30;
const WEB_DEFAULT_EXTENSION_COUNT: usize = 20;
const WEB_DEFAULT_RV64_SPIKE_EXTENSIONS: &[&str] = &[
    "B",
    "C",
    "D",
    "F",
    "H",
    "I",
    "M",
    "Q",
    "S",
    "Sdext",
    "Sm",
    "Smdbltrp",
    "Smrnmi",
    "Svinval",
    "Zaamo",
    "Zabha",
    "Zacas",
    "Zalasr",
    "Zalrsc",
    "Zawrs",
    "Zba",
    "Zbb",
    "Zbc",
    "Zbkb",
    "Zbkx",
    "Zbs",
    "Zca",
    "Zcb",
    "Zcd",
    "Zcmop",
    "Zcmp",
    "Zcmt",
    "Zfa",
    "Zfbfmin",
    "Zfh",
    "Zfhmin",
    "Zicbom",
    "Zicbop",
    "Zicboz",
    "Zicfilp",
    "Zicfiss",
    "Zicond",
    "Zicsr",
    "Zifencei",
    "Zihintntl",
    "Zihintpause",
    "Zimop",
    "Zkn",
    "Zknd",
    "Zkne",
    "Zknh",
    "Zksed",
    "Zksh",
    "Zvbb",
    "Zvbc",
    "Zvfbfmin",
    "Zvfbfwma",
    "Zvkg",
    "Zvkned",
    "Zvknha",
    "Zvks",
    "Zvksed",
    "Zvksh",
    "Zvl32b",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct WriteConfigRequest {
    name: String,
    #[serde(default)]
    description: Option<String>,
    config: RunConfigDocument,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ValidateConfigRequest {
    config: RunConfigDocument,
}

#[derive(Debug, Serialize)]
struct ValidateConfigResponse {
    valid: bool,
    error: Option<String>,
}

#[derive(Debug, Serialize)]
struct DeleteConfigResponse {
    deleted: bool,
    id: String,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct CreateTimelineJobRequest {
    candidate_id: String,
}

#[derive(Debug, Serialize)]
struct JobResultResponse {
    job_id: String,
    kind: String,
    status: JobStatus,
    available: bool,
    overview: Option<Value>,
    sections: Vec<ResultSection>,
    execution_reports: Vec<ExecutionReportSection>,
    replay_candidates: Vec<ReplayCandidate>,
    timeline_candidates: Vec<TimelineCandidate>,
    related_timelines: Vec<RelatedTimelineJob>,
    message: Option<String>,
}

#[derive(Debug, Serialize)]
struct JobListEntry {
    id: String,
    kind: String,
    status: JobStatus,
    created_at_ms: u128,
    updated_at_ms: u128,
    started_at_ms: Option<u128>,
    finished_at_ms: Option<u128>,
    message: Option<String>,
    exit_code: Option<i32>,
    event_count: usize,
}

#[derive(Debug, Serialize)]
struct HealthResponse {
    status: &'static str,
    version: &'static str,
    queued_jobs: usize,
    running_jobs: usize,
    completed_jobs: usize,
}

#[derive(Debug, Serialize)]
struct ServiceBootstrapResponse {
    version: &'static str,
    bind_ip: IpAddr,
    bind_port: u16,
    active_bind_ip: IpAddr,
    active_bind_port: u16,
    password_required: bool,
    restart_required: bool,
}

#[derive(Debug, Serialize)]
struct ServiceSettingsResponse {
    bind_ip: IpAddr,
    bind_port: u16,
    active_bind_ip: IpAddr,
    active_bind_port: u16,
    password_enabled: bool,
    restart_required: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct UpdateServiceSettingsRequest {
    bind_ip: IpAddr,
    bind_port: u16,
    #[serde(default)]
    password_update: PasswordUpdateRequest,
}

#[derive(Debug, Deserialize, Default)]
#[serde(rename_all = "snake_case", tag = "mode")]
enum PasswordUpdateRequest {
    #[default]
    Keep,
    Clear,
    Set {
        value: String,
    },
}

#[derive(Debug, Serialize)]
struct PluginsResponse {
    load_error: Option<String>,
    plugins: Vec<PluginSummary>,
}

#[derive(Debug, Serialize)]
struct PluginSummary {
    core_id: String,
    metadata: PluginMetadataSummary,
    capabilities: Vec<PluginCapabilitySummary>,
    doctor_report: PluginDoctorReport,
    doctor_counts: PluginDoctorCounts,
}

#[derive(Debug, Serialize)]
struct PluginMetadataSummary {
    rv32: IsaProfileSummary,
    rv64: IsaProfileSummary,
    program_mem_range: (u64, u64),
    strict_multihart_facts: Option<riscv_fuzz_plugin_api::metadata::StrictMultihartExecutionFacts>,
}

#[derive(Debug, Serialize)]
struct IsaProfileSummary {
    supported: bool,
    supports_dual_hart: bool,
    max_hart_count: u32,
    coverage_modes: Vec<CoverageMode>,
    aligned_access: bool,
    unaligned_access: bool,
    max_float_extension: String,
    extensions: Vec<String>,
}

#[derive(Debug, Serialize)]
struct PluginDoctorCounts {
    pass: usize,
    disabled: usize,
    unsupported: usize,
    warn: usize,
    fail: usize,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
enum PluginCapabilityState {
    Enabled,
    Disabled,
    Unsupported,
}

#[derive(Debug, Serialize)]
struct PluginCapabilitySummary {
    key: String,
    label: String,
    state: PluginCapabilityState,
    supported: bool,
    enabled: bool,
    reason: String,
}

#[derive(Debug, Serialize)]
struct ResultSection {
    id: String,
    title: String,
    report_type: String,
    stage: String,
    data: Value,
    detail_available: bool,
    summary_only: bool,
}

#[derive(Debug, Serialize)]
struct ExecutionReportSection {
    id: String,
    title: String,
    core_id: String,
    isa_base: String,
    data: Value,
    detail_available: bool,
    summary_only: bool,
}

#[derive(Debug, Serialize)]
struct ReplayCandidate {
    id: String,
    title: String,
    group_id: Option<String>,
}

#[derive(Debug, Serialize)]
struct TimelineCandidate {
    id: String,
    title: String,
}

#[derive(Debug, Serialize)]
struct RelatedTimelineJob {
    job_id: String,
    status: JobStatus,
    title: String,
    result: Option<Value>,
}

#[derive(Debug, Serialize)]
struct ApiErrorBody {
    error: String,
}

#[derive(Debug, thiserror::Error)]
enum WebError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("config error: {0}")]
    Config(String),
    #[error("server error: {0}")]
    Server(#[from] axum::Error),
}

#[derive(Debug)]
struct ApiError {
    status: StatusCode,
    message: String,
}

impl ApiError {
    fn bad_request(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::BAD_REQUEST,
            message: message.into(),
        }
    }

    fn not_found(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::NOT_FOUND,
            message: message.into(),
        }
    }

    fn internal(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::INTERNAL_SERVER_ERROR,
            message: message.into(),
        }
    }

    fn unauthorized(message: impl Into<String>) -> Self {
        Self {
            status: StatusCode::UNAUTHORIZED,
            message: message.into(),
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.status,
            Json(ApiErrorBody {
                error: self.message,
            }),
        )
            .into_response()
    }
}

async fn require_api_password(
    State(state): State<Arc<AppState>>,
    request: Request,
    next: Next,
) -> Result<Response, ApiError> {
    if request.method() == Method::OPTIONS {
        return Ok(next.run(request).await);
    }

    let expected_password = {
        let settings = state.service_settings.read().await;
        settings.password.clone()
    };
    let Some(expected_password) = expected_password.filter(|value| !value.trim().is_empty()) else {
        return Ok(next.run(request).await);
    };
    let provided_password = request
        .headers()
        .get(SERVICE_PASSWORD_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .unwrap_or_default();
    if provided_password != expected_password {
        return Err(ApiError::unauthorized("password required"));
    }
    Ok(next.run(request).await)
}

async fn health(State(state): State<Arc<AppState>>) -> Json<HealthResponse> {
    let jobs = state.jobs.read().await;
    let queued_jobs = jobs
        .values()
        .filter(|job| matches!(job.status, JobStatus::Queued))
        .count();
    let running_jobs = jobs
        .values()
        .filter(|job| matches!(job.status, JobStatus::Running))
        .count();
    let completed_jobs = jobs.values().filter(|job| job.status.is_terminal()).count();
    Json(HealthResponse {
        status: "ok",
        version: env!("CARGO_PKG_VERSION"),
        queued_jobs,
        running_jobs,
        completed_jobs,
    })
}

async fn get_service_bootstrap(
    State(state): State<Arc<AppState>>,
) -> Json<ServiceBootstrapResponse> {
    let settings = state.service_settings.read().await.clone();
    Json(service_bootstrap_response(&state, &settings))
}

async fn get_service_settings(State(state): State<Arc<AppState>>) -> Json<ServiceSettingsResponse> {
    let settings = state.service_settings.read().await.clone();
    Json(service_settings_response(&state, &settings))
}

async fn update_service_settings(
    State(state): State<Arc<AppState>>,
    Json(request): Json<UpdateServiceSettingsRequest>,
) -> Result<Json<ServiceSettingsResponse>, ApiError> {
    let current = state.service_settings.read().await.clone();
    let next = apply_service_settings_update(current, request)?;
    write_service_settings(&state.service_config, &next).await?;
    {
        let mut settings = state.service_settings.write().await;
        *settings = next.clone();
    }
    Ok(Json(service_settings_response(&state, &next)))
}

async fn plugins() -> Json<PluginsResponse> {
    let discovery = PluginManager::discover();
    match PluginManager::from_discovery(discovery) {
        Ok(manager) => Json(PluginsResponse {
            load_error: None,
            plugins: manager
                .registered_plugins()
                .into_iter()
                .map(plugin_summary)
                .collect(),
        }),
        Err(error) => Json(PluginsResponse {
            load_error: Some(error),
            plugins: Vec::new(),
        }),
    }
}

async fn list_configs(
    State(state): State<Arc<AppState>>,
) -> Result<Json<ConfigListResponse>, ApiError> {
    seed_managed_configs(&state.config_store).await?;
    let mut configs = list_user_configs(&state.config_store).await?;
    configs.sort_by(|left, right| left.name.cmp(&right.name));
    Ok(Json(ConfigListResponse {
        draft_templates: default_draft_templates(),
        configs,
    }))
}

async fn get_config(
    State(state): State<Arc<AppState>>,
    AxumPath(config_id): AxumPath<String>,
) -> Result<Json<WebConfigRecord>, ApiError> {
    seed_managed_configs(&state.config_store).await?;
    Ok(Json(
        load_web_config(&state.config_store, &config_id).await?,
    ))
}

async fn create_config(
    State(state): State<Arc<AppState>>,
    Json(request): Json<WriteConfigRequest>,
) -> Result<Json<WebConfigRecord>, ApiError> {
    validate_web_run_config(&request.config)?;
    let name = normalized_required_name(&request.name)?;
    fs::create_dir_all(&state.config_store.user_dir)
        .await
        .map_err(|error| {
            ApiError::internal(format!(
                "failed to create config store {}: {error}",
                state.config_store.user_dir.display()
            ))
        })?;

    let id = allocate_user_config_id(&state.config_store, &name).await?;
    let now = now_ms();
    let record = StoredConfigRecord {
        id: id.clone(),
        name,
        description: normalized_optional_text(request.description),
        created_at_ms: now,
        updated_at_ms: now,
        config: request.config,
    };
    write_user_config_record(&state.config_store, &record).await?;
    Ok(Json(user_record_to_web(record)))
}

async fn update_config(
    State(state): State<Arc<AppState>>,
    AxumPath(config_id): AxumPath<String>,
    Json(request): Json<WriteConfigRequest>,
) -> Result<Json<WebConfigRecord>, ApiError> {
    validate_web_run_config(&request.config)?;
    let mut existing = read_user_config_record(&state.config_store, &config_id).await?;
    existing.name = normalized_required_name(&request.name)?;
    existing.description = normalized_optional_text(request.description);
    existing.config = request.config;
    existing.updated_at_ms = now_ms();
    write_user_config_record(&state.config_store, &existing).await?;
    Ok(Json(user_record_to_web(existing)))
}

async fn delete_config(
    State(state): State<Arc<AppState>>,
    AxumPath(config_id): AxumPath<String>,
) -> Result<Json<DeleteConfigResponse>, ApiError> {
    let path = user_config_path(&state.config_store, &config_id)?;
    fs::remove_file(&path)
        .await
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => {
                ApiError::not_found(format!("config `{config_id}` was not found"))
            }
            _ => ApiError::internal(format!("failed to delete {}: {error}", path.display())),
        })?;
    Ok(Json(DeleteConfigResponse {
        deleted: true,
        id: config_id,
    }))
}

async fn validate_config(
    Json(request): Json<ValidateConfigRequest>,
) -> Json<ValidateConfigResponse> {
    match validate_web_run_config(&request.config) {
        Ok(()) => Json(ValidateConfigResponse {
            valid: true,
            error: None,
        }),
        Err(error) => Json(ValidateConfigResponse {
            valid: false,
            error: Some(error.message),
        }),
    }
}

async fn list_jobs(State(state): State<Arc<AppState>>) -> Json<Vec<JobRecord>> {
    let mut jobs = state
        .jobs
        .read()
        .await
        .values()
        .cloned()
        .collect::<Vec<_>>();
    jobs.sort_by(|left, right| right.created_at_ms.cmp(&left.created_at_ms));
    Json(jobs)
}

async fn list_job_summaries(State(state): State<Arc<AppState>>) -> Json<Vec<JobListEntry>> {
    let mut jobs = state
        .jobs
        .read()
        .await
        .values()
        .map(job_list_entry)
        .collect::<Vec<_>>();
    jobs.sort_by(|left, right| right.created_at_ms.cmp(&left.created_at_ms));
    Json(jobs)
}

async fn get_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<JobRecord>, ApiError> {
    let jobs = state.jobs.read().await;
    let job = jobs
        .get(&job_id)
        .cloned()
        .ok_or_else(|| ApiError::not_found(format!("job `{job_id}` was not found")))?;
    Ok(Json(job))
}

async fn get_job_result(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<JobResultResponse>, ApiError> {
    get_job_result_with_mode(state, job_id, ResultAggregationMode::Full).await
}

async fn get_job_result_summary(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<JobResultResponse>, ApiError> {
    get_job_result_with_mode(state, job_id, ResultAggregationMode::Summary).await
}

async fn get_job_result_with_mode(
    state: Arc<AppState>,
    job_id: String,
    mode: ResultAggregationMode,
) -> Result<Json<JobResultResponse>, ApiError> {
    let job = {
        let jobs = state.jobs.read().await;
        jobs.get(&job_id)
            .cloned()
            .ok_or_else(|| ApiError::not_found(format!("job `{job_id}` was not found")))?
    };

    let related_timelines = collect_related_timeline_jobs(&state, &job_id).await?;
    let Some(root) = job_result_root(&job).await? else {
        let message = if job.status.is_terminal() {
            "this job has not produced structured result data yet"
        } else {
            "job is still running"
        };
        return Ok(Json(JobResultResponse {
            job_id,
            kind: job.kind.clone(),
            status: job.status,
            available: false,
            overview: Some(serde_json::json!({
                "schema_version": 1,
                "report_type": "job_status",
                "job": job_status_overview(&job),
            })),
            sections: Vec::new(),
            execution_reports: Vec::new(),
            replay_candidates: Vec::new(),
            timeline_candidates: Vec::new(),
            related_timelines,
            message: Some(message.to_string()),
        }));
    };

    let aggregated = tokio::task::spawn_blocking({
        let root = root.clone();
        let kind = job.kind.clone();
        move || build_job_result_view(&root, &kind, mode)
    })
    .await
    .map_err(|error| ApiError::internal(format!("result aggregation task failed: {error}")))??;

    Ok(Json(JobResultResponse {
        job_id,
        kind: job.kind.clone(),
        status: job.status,
        available: aggregated.overview.is_some()
            || !aggregated.sections.is_empty()
            || !aggregated.execution_reports.is_empty()
            || !aggregated.replay_candidates.is_empty(),
        overview: aggregated.overview,
        sections: aggregated.sections,
        execution_reports: aggregated.execution_reports,
        replay_candidates: aggregated.replay_candidates,
        timeline_candidates: aggregated.timeline_candidates,
        related_timelines,
        message: None,
    }))
}

#[derive(Debug, Deserialize)]
struct ResultSectionQuery {
    section_id: String,
}

#[derive(Debug, Deserialize)]
struct ExecutionReportQuery {
    report_id: String,
}

async fn get_job_result_section(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    Query(query): Query<ResultSectionQuery>,
) -> Result<Json<ResultSection>, ApiError> {
    let root = artifact_root_for_job(&state, &job_id).await?;
    let path = resolve_artifact_path(&root, &query.section_id).await?;
    let section = load_result_section(&path, &query.section_id, true)?.ok_or_else(|| {
        ApiError::not_found(format!("section `{}` was not found", query.section_id))
    })?;
    Ok(Json(section))
}

async fn get_job_execution_report(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    Query(query): Query<ExecutionReportQuery>,
) -> Result<Json<ExecutionReportSection>, ApiError> {
    let root = artifact_root_for_job(&state, &job_id).await?;
    let path = resolve_artifact_path(&root, &query.report_id).await?;
    let report =
        load_execution_report_section(&path, &query.report_id, true)?.ok_or_else(|| {
            ApiError::not_found(format!(
                "execution report `{}` was not found",
                query.report_id
            ))
        })?;
    Ok(Json(report))
}

async fn create_diff_job(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateDiffJobRequest>,
) -> Result<Json<JobRecord>, ApiError> {
    create_diff_job_inner(state, request).await
}

async fn create_diff_spike_job(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateDiffSpikeJobRequest>,
) -> Result<Json<JobRecord>, ApiError> {
    create_diff_spike_job_inner(state, request).await
}

async fn create_replay_job(
    State(state): State<Arc<AppState>>,
    Json(request): Json<CreateReplayJobRequest>,
) -> Result<Json<JobRecord>, ApiError> {
    create_replay_job_inner(state, request).await
}

async fn create_job_replay(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    Json(request): Json<CreateReplayFromResultRequest>,
) -> Result<Json<JobRecord>, ApiError> {
    let candidate_id = request.candidate_id.trim();
    if candidate_id.is_empty() {
        return Err(ApiError::bad_request("replay candidate_id is required"));
    }
    let source_job = {
        let jobs = state.jobs.read().await;
        jobs.get(&job_id)
            .cloned()
            .ok_or_else(|| ApiError::not_found(format!("job `{job_id}` was not found")))?
    };
    let root = artifact_root_for_job(&state, &job_id).await?;
    let testcase_path = resolve_artifact_path(&root, candidate_id).await?;
    if file_name_string(&testcase_path) != "testcase.json" {
        return Err(ApiError::bad_request(
            "replay candidate must point to testcase.json",
        ));
    }

    let mut config = replay_config_from_source_job(&source_job);
    config.replay.testcase_path = testcase_path;

    let request_value = serde_json::json!({
        "quick_replay": true,
        "source_job_id": job_id,
        "source_job_kind": source_job.kind,
        "candidate_id": candidate_id,
    });

    create_replay_job_with_request_value(state, config, request_value).await
}

async fn create_diff_job_inner(
    state: Arc<AppState>,
    request: CreateDiffJobRequest,
) -> Result<Json<JobRecord>, ApiError> {
    let request_value =
        serde_json::to_value(&request).map_err(|error| ApiError::internal(error.to_string()))?;
    let kind = RunKind::Diff.slug();
    let (job_id, job_home) = allocate_job_home(&state, kind).await?;
    let run_dir = job_home.join("run");
    fs::create_dir_all(&run_dir).await.map_err(|error| {
        ApiError::internal(format!(
            "failed to create run directory {}: {error}",
            run_dir.display()
        ))
    })?;
    let config = diff_config_for_web_run(&job_home, request.config)?;
    let request_value = effective_request_value(request_value, &config)?;

    spawn_backend_job(
        state,
        NewJob {
            id: job_id,
            kind: kind.to_string(),
            job_home,
            run_root: Some(run_dir.clone()),
            artifact_root: Some(run_dir.clone()),
            output_file: Some(run_dir.join("final_report.json")),
            request: request_value,
            execution: JobExecution::Diff { config, run_dir },
        },
    )
    .await
}

async fn create_diff_spike_job_inner(
    state: Arc<AppState>,
    request: CreateDiffSpikeJobRequest,
) -> Result<Json<JobRecord>, ApiError> {
    let request_value =
        serde_json::to_value(&request).map_err(|error| ApiError::internal(error.to_string()))?;
    let kind = RunKind::DiffSpike.slug();
    let (job_id, job_home) = allocate_job_home(&state, kind).await?;
    let run_dir = job_home.join("run");
    fs::create_dir_all(&run_dir).await.map_err(|error| {
        ApiError::internal(format!(
            "failed to create run directory {}: {error}",
            run_dir.display()
        ))
    })?;
    let config = diff_spike_config_for_web_run(&job_home, request.config)?;
    let request_value = effective_request_value(request_value, &config)?;

    spawn_backend_job(
        state,
        NewJob {
            id: job_id,
            kind: kind.to_string(),
            job_home,
            run_root: Some(run_dir.clone()),
            artifact_root: Some(run_dir.clone()),
            output_file: Some(run_dir.join("final_report.json")),
            request: request_value,
            execution: JobExecution::DiffSpike { config, run_dir },
        },
    )
    .await
}

async fn create_replay_job_inner(
    state: Arc<AppState>,
    request: CreateReplayJobRequest,
) -> Result<Json<JobRecord>, ApiError> {
    let request_value =
        serde_json::to_value(&request).map_err(|error| ApiError::internal(error.to_string()))?;
    create_replay_job_with_request_value(state, request.config, request_value).await
}

async fn create_replay_job_with_request_value(
    state: Arc<AppState>,
    config: ReplayRunConfig,
    request_value: Value,
) -> Result<Json<JobRecord>, ApiError> {
    let kind = RunKind::Replay.slug();
    let (job_id, job_home) = allocate_job_home(&state, kind).await?;
    let run_dir = job_home.join("run");
    fs::create_dir_all(&run_dir).await.map_err(|error| {
        ApiError::internal(format!(
            "failed to create run directory {}: {error}",
            run_dir.display()
        ))
    })?;
    let config = replay_config_for_web_run(&job_home, config)?;
    let request_value = effective_request_value(request_value, &config)?;

    spawn_backend_job(
        state,
        NewJob {
            id: job_id,
            kind: kind.to_string(),
            job_home,
            run_root: Some(run_dir.clone()),
            artifact_root: Some(run_dir.clone()),
            output_file: Some(run_dir.join("final_report.json")),
            request: request_value,
            execution: JobExecution::Replay { config, run_dir },
        },
    )
    .await
}

async fn create_job_timeline(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
    Json(request): Json<CreateTimelineJobRequest>,
) -> Result<Json<JobRecord>, ApiError> {
    let candidate_id = request.candidate_id.trim();
    if candidate_id.is_empty() {
        return Err(ApiError::bad_request("timeline candidate_id is required"));
    }
    let root = artifact_root_for_job(&state, &job_id).await?;
    let execution_output = resolve_artifact_path(&root, candidate_id).await?;
    spawn_timeline_job(
        state,
        Some(job_id),
        execution_output,
        serde_json::to_value(&request).map_err(|error| ApiError::internal(error.to_string()))?,
    )
    .await
}

async fn spawn_timeline_job(
    state: Arc<AppState>,
    source_job_id: Option<String>,
    execution_output: PathBuf,
    request: Value,
) -> Result<Json<JobRecord>, ApiError> {
    let (job_id, job_home) = allocate_job_home(&state, "render-timeline").await?;
    let output = job_home.join("execution_timeline.svg");

    let request = serde_json::json!({
        "source_job_id": source_job_id,
        "execution_output": execution_output,
        "request": request,
    });

    spawn_backend_job(
        state,
        NewJob {
            id: job_id,
            kind: "render-timeline".to_string(),
            job_home,
            run_root: None,
            artifact_root: output.parent().map(Path::to_path_buf),
            output_file: Some(output.with_extension("json")),
            request,
            execution: JobExecution::RenderTimeline {
                execution_output,
                output,
            },
        },
    )
    .await
}

async fn cancel_job(
    State(state): State<Arc<AppState>>,
    AxumPath(job_id): AxumPath<String>,
) -> Result<Json<JobRecord>, ApiError> {
    {
        let mut handles = state.handles.lock().await;
        if let Some(handle) = handles.remove(&job_id) {
            handle.abort();
        }
    }

    append_event(&state, &job_id, JobEventStream::System, "cancelled by user").await;
    let mut jobs = state.jobs.write().await;
    let job = jobs
        .get_mut(&job_id)
        .ok_or_else(|| ApiError::not_found(format!("job `{job_id}` was not found")))?;
    if !job.status.is_terminal() {
        let now = now_ms();
        job.status = JobStatus::Cancelled;
        job.updated_at_ms = now;
        job.finished_at_ms = Some(now);
        job.message = Some("cancelled by user".to_string());
    }
    Ok(Json(job.clone()))
}

struct NewJob {
    id: String,
    kind: String,
    job_home: PathBuf,
    run_root: Option<PathBuf>,
    artifact_root: Option<PathBuf>,
    output_file: Option<PathBuf>,
    request: serde_json::Value,
    execution: JobExecution,
}

enum JobExecution {
    Diff {
        config: DiffRunConfig,
        run_dir: PathBuf,
    },
    DiffSpike {
        config: DiffSpikeRunConfig,
        run_dir: PathBuf,
    },
    Replay {
        config: ReplayRunConfig,
        run_dir: PathBuf,
    },
    RenderTimeline {
        execution_output: PathBuf,
        output: PathBuf,
    },
}

#[derive(Default)]
struct ArtifactWatchState {
    seen_reports: HashSet<String>,
    seen_timeline_candidates: HashSet<String>,
}

async fn spawn_backend_job(
    state: Arc<AppState>,
    new_job: NewJob,
) -> Result<Json<JobRecord>, ApiError> {
    let command = vec!["web-backend".to_string(), new_job.kind.clone()];
    let now = now_ms();
    let job = JobRecord {
        id: new_job.id.clone(),
        kind: new_job.kind.clone(),
        status: JobStatus::Queued,
        created_at_ms: now,
        updated_at_ms: now,
        started_at_ms: None,
        finished_at_ms: None,
        job_home: new_job.job_home.clone(),
        run_root: new_job.run_root.clone(),
        artifact_root: new_job.artifact_root.clone(),
        output_file: new_job.output_file.clone(),
        command,
        message: Some("queued".to_string()),
        exit_code: None,
        request: new_job.request,
        events: vec![JobEvent {
            timestamp_ms: now,
            stream: JobEventStream::System,
            line: format!("queued {}", new_job.kind),
        }],
    };
    state
        .jobs
        .write()
        .await
        .insert(new_job.id.clone(), job.clone());

    let task_state = Arc::clone(&state);
    let task_job_id = new_job.id.clone();
    let artifact_root = new_job
        .artifact_root
        .clone()
        .or_else(|| new_job.run_root.clone());
    let execution = new_job.execution;
    let handle = tokio::spawn(async move {
        run_backend_job(task_state, task_job_id, execution, artifact_root).await;
    });
    state.handles.lock().await.insert(new_job.id, handle);
    Ok(Json(job))
}

async fn run_backend_job(
    state: Arc<AppState>,
    job_id: String,
    execution: JobExecution,
    artifact_root: Option<PathBuf>,
) {
    mark_job_running(&state, &job_id).await;
    append_event(
        &state,
        &job_id,
        JobEventStream::System,
        "running inside web backend",
    )
    .await;

    let watch_state = Arc::new(Mutex::new(ArtifactWatchState::default()));
    let watcher = artifact_root.clone().map(|root| {
        let watcher_state = Arc::clone(&state);
        let watcher_job_id = job_id.clone();
        let watcher_scan_state = Arc::clone(&watch_state);
        tokio::spawn(async move {
            watch_job_artifacts(watcher_state, watcher_job_id, root, watcher_scan_state).await;
        })
    });

    let outcome = match execution {
        JobExecution::Diff { config, run_dir } => cli_runtime::run_diff(&config, run_dir).await,
        JobExecution::DiffSpike { config, run_dir } => {
            cli_runtime::run_diff_spike(&config, run_dir).await
        }
        JobExecution::Replay { config, run_dir } => cli_runtime::run_replay(&config, run_dir).await,
        JobExecution::RenderTimeline {
            execution_output,
            output,
        } => cli_runtime::render_timeline(execution_output, output),
    };

    if let Some(root) = artifact_root.as_ref() {
        emit_artifact_events(&state, &job_id, root, &watch_state).await;
    }
    if let Some(handle) = watcher {
        handle.abort();
        let _ = handle.await;
    }

    let (job_status, message, exit_code) = match outcome {
        Ok(()) => (
            JobStatus::Passed,
            Some("backend task completed successfully".to_string()),
            Some(0),
        ),
        Err(error) => (JobStatus::Failed, Some(error), Some(1)),
    };

    finish_job(&state, &job_id, job_status, message, exit_code).await;
    remove_job_handle(&state, &job_id).await;
}

async fn watch_job_artifacts(
    state: Arc<AppState>,
    job_id: String,
    root: PathBuf,
    watch_state: Arc<Mutex<ArtifactWatchState>>,
) {
    loop {
        emit_artifact_events(&state, &job_id, &root, &watch_state).await;
        sleep(Duration::from_millis(1200)).await;
    }
}

async fn emit_artifact_events(
    state: &AppState,
    job_id: &str,
    root: &Path,
    watch_state: &Mutex<ArtifactWatchState>,
) {
    let events = {
        let mut state = watch_state.lock().await;
        scan_artifact_events(root, &mut state)
    };
    for line in events {
        append_event(state, job_id, JobEventStream::System, line).await;
    }
}

fn scan_artifact_events(root: &Path, watch_state: &mut ArtifactWatchState) -> Vec<String> {
    let mut files = Vec::new();
    if collect_json_files(root, &mut files).is_err() {
        return Vec::new();
    }
    files.sort();

    let mut events = Vec::new();
    for path in files {
        let relative = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = file_name_string(&path);

        if file_name == "execution_output.json" {
            if watch_state
                .seen_timeline_candidates
                .insert(relative.clone())
            {
                events.push(format!(
                    "{} is ready for timeline rendering",
                    timeline_candidate_title(&relative)
                ));
            }
            continue;
        }

        if watch_state.seen_reports.contains(&relative) {
            continue;
        }

        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let report_type = value
            .get("report_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if report_type.is_empty() {
            continue;
        }

        watch_state.seen_reports.insert(relative.clone());
        events.push(format!(
            "{} is available",
            report_title(&relative, &report_type)
        ));
    }
    events
}

async fn mark_job_running(state: &AppState, job_id: &str) {
    let mut jobs = state.jobs.write().await;
    let Some(job) = jobs.get_mut(job_id) else {
        return;
    };
    if matches!(job.status, JobStatus::Cancelled) {
        return;
    }
    let now = now_ms();
    job.status = JobStatus::Running;
    job.updated_at_ms = now;
    job.started_at_ms = Some(now);
    job.message = Some("running".to_string());
}

async fn finish_job(
    state: &AppState,
    job_id: &str,
    status: JobStatus,
    message: Option<String>,
    exit_code: Option<i32>,
) {
    let mut jobs = state.jobs.write().await;
    let Some(job) = jobs.get_mut(job_id) else {
        return;
    };
    if matches!(job.status, JobStatus::Cancelled) {
        return;
    }
    let now = now_ms();
    job.status = status;
    job.updated_at_ms = now;
    job.finished_at_ms = Some(now);
    job.message = message;
    job.exit_code = exit_code;
}

async fn append_event(
    state: &AppState,
    job_id: &str,
    stream: JobEventStream,
    line: impl Into<String>,
) {
    let mut jobs = state.jobs.write().await;
    let Some(job) = jobs.get_mut(job_id) else {
        return;
    };
    let now = now_ms();
    job.updated_at_ms = now;
    job.events.push(JobEvent {
        timestamp_ms: now,
        stream,
        line: line.into(),
    });
    if job.events.len() > MAX_EVENTS_PER_JOB {
        let excess = job.events.len() - MAX_EVENTS_PER_JOB;
        job.events.drain(0..excess);
    }
}

async fn remove_job_handle(state: &AppState, job_id: &str) {
    state.handles.lock().await.remove(job_id);
}

async fn allocate_job_home(state: &AppState, kind: &str) -> Result<(String, PathBuf), ApiError> {
    let slug = slugify(kind);
    loop {
        let job_number = state.next_job_id.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("{slug}-{job_number:06}");
        if state.jobs.read().await.contains_key(&job_id) {
            continue;
        }

        let job_home = state.run_root.join(&job_id);
        match fs::try_exists(&job_home).await {
            Ok(true) => continue,
            Ok(false) => {}
            Err(error) => {
                return Err(ApiError::internal(format!(
                    "failed to inspect job directory {}: {error}",
                    job_home.display()
                )));
            }
        }

        fs::create_dir_all(&job_home).await.map_err(|error| {
            ApiError::internal(format!(
                "failed to create job directory {}: {error}",
                job_home.display()
            ))
        })?;
        return Ok((job_id, job_home));
    }
}

fn effective_request_value<T: Serialize>(
    mut request_value: Value,
    effective_config: &T,
) -> Result<Value, ApiError> {
    let config_value = serde_json::to_value(effective_config)
        .map_err(|error| ApiError::internal(error.to_string()))?;
    match &mut request_value {
        Value::Object(map) => {
            map.insert("config".to_string(), config_value);
            Ok(request_value)
        }
        _ => Ok(serde_json::json!({
            "request": request_value,
            "config": config_value,
        })),
    }
}

fn service_bootstrap_response(
    state: &AppState,
    settings: &StoredServiceSettings,
) -> ServiceBootstrapResponse {
    ServiceBootstrapResponse {
        version: env!("CARGO_PKG_VERSION"),
        bind_ip: settings.bind_ip,
        bind_port: settings.bind_port,
        active_bind_ip: state.active_bind.ip(),
        active_bind_port: state.active_bind.port(),
        password_required: settings.password_enabled(),
        restart_required: settings.socket_addr() != state.active_bind,
    }
}

fn service_settings_response(
    state: &AppState,
    settings: &StoredServiceSettings,
) -> ServiceSettingsResponse {
    ServiceSettingsResponse {
        bind_ip: settings.bind_ip,
        bind_port: settings.bind_port,
        active_bind_ip: state.active_bind.ip(),
        active_bind_port: state.active_bind.port(),
        password_enabled: settings.password_enabled(),
        restart_required: settings.socket_addr() != state.active_bind,
    }
}

fn apply_service_settings_update(
    mut current: StoredServiceSettings,
    update: UpdateServiceSettingsRequest,
) -> Result<StoredServiceSettings, ApiError> {
    current.bind_ip = update.bind_ip;
    current.bind_port = update.bind_port;
    current.password = match update.password_update {
        PasswordUpdateRequest::Keep => current.password,
        PasswordUpdateRequest::Clear => None,
        PasswordUpdateRequest::Set { value } => {
            let value = value.trim();
            if value.is_empty() {
                return Err(ApiError::bad_request(
                    "password cannot be empty when password_update.mode is `set`",
                ));
            }
            Some(value.to_string())
        }
    };
    Ok(current)
}

async fn load_or_seed_service_settings(
    store: &ServiceConfigStore,
    fallback_bind: SocketAddr,
) -> Result<StoredServiceSettings, WebError> {
    if let Some(parent) = store.path.parent() {
        fs::create_dir_all(parent).await?;
    }

    let settings = match fs::read_to_string(&store.path).await {
        Ok(raw) => toml::from_str::<StoredServiceSettings>(&raw).map_err(|error| {
            WebError::Config(format!(
                "failed to parse service config {}: {error}",
                store.path.display()
            ))
        })?,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let settings = StoredServiceSettings::from_bind(fallback_bind);
            write_service_settings_blocking(store, &settings).await?;
            settings
        }
        Err(error) => return Err(WebError::Io(error)),
    };

    Ok(StoredServiceSettings {
        password: normalized_optional_text(settings.password),
        ..settings
    })
}

async fn write_service_settings(
    store: &ServiceConfigStore,
    settings: &StoredServiceSettings,
) -> Result<(), ApiError> {
    write_service_settings_blocking(store, settings)
        .await
        .map_err(|error| ApiError::internal(error.to_string()))
}

async fn write_service_settings_blocking(
    store: &ServiceConfigStore,
    settings: &StoredServiceSettings,
) -> Result<(), WebError> {
    let serialized = toml::to_string_pretty(settings).map_err(|error| {
        WebError::Config(format!(
            "failed to encode service config {}: {error}",
            store.path.display()
        ))
    })?;
    fs::write(&store.path, serialized)
        .await
        .map_err(WebError::Io)
}

async fn list_user_configs(store: &ConfigStore) -> Result<Vec<WebConfigRecord>, ApiError> {
    let mut entries = match fs::read_dir(&store.user_dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => {
            return Err(ApiError::internal(format!(
                "failed to read user config directory {}: {error}",
                store.user_dir.display()
            )));
        }
    };

    let mut configs = Vec::new();
    while let Some(entry) = entries.next_entry().await.map_err(|error| {
        ApiError::internal(format!(
            "failed to read user config entry under {}: {error}",
            store.user_dir.display()
        ))
    })? {
        let path = entry.path();
        if !path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let raw = fs::read_to_string(&path).await.map_err(|error| {
            ApiError::internal(format!("failed to read {}: {error}", path.display()))
        })?;
        let record = parse_stored_config_record(&raw, &path)?;
        configs.push(user_record_to_web(record));
    }
    Ok(configs)
}

async fn seed_managed_configs(store: &ConfigStore) -> Result<(), ApiError> {
    fs::create_dir_all(&store.user_dir).await.map_err(|error| {
        ApiError::internal(format!(
            "failed to create config store {}: {error}",
            store.user_dir.display()
        ))
    })?;
    purge_imported_template_configs(store).await?;

    let mut entries = match fs::read_dir(&store.template_seed_dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(ApiError::internal(format!(
                "failed to read template config directory {}: {error}",
                store.template_seed_dir.display()
            )));
        }
    };

    while let Some(entry) = entries.next_entry().await.map_err(|error| {
        ApiError::internal(format!(
            "failed to read template config entry under {}: {error}",
            store.template_seed_dir.display()
        ))
    })? {
        let path = entry.path();
        if !path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("toml"))
        {
            continue;
        }

        let stem = path
            .file_stem()
            .and_then(OsStr::to_str)
            .unwrap_or("template");
        let raw = fs::read_to_string(&path).await.map_err(|error| {
            ApiError::internal(format!("failed to read {}: {error}", path.display()))
        })?;
        let config = parse_seed_template_config(stem, &raw, &path)?;
        let now = now_ms();
        let record = StoredConfigRecord {
            id: allocate_user_config_id(store, &humanize_config_name(stem)).await?,
            name: humanize_config_name(stem),
            description: Some("Imported template".to_string()),
            created_at_ms: now,
            updated_at_ms: now,
            config,
        };
        write_user_config_record(store, &record).await?;
    }
    Ok(())
}

async fn load_web_config(
    store: &ConfigStore,
    config_id: &str,
) -> Result<WebConfigRecord, ApiError> {
    read_user_config_record(store, config_id)
        .await
        .map(user_record_to_web)
}

fn user_record_to_web(record: StoredConfigRecord) -> WebConfigRecord {
    WebConfigRecord {
        id: record.id,
        name: record.name,
        description: record.description,
        created_at_ms: record.created_at_ms,
        updated_at_ms: record.updated_at_ms,
        config: record.config,
    }
}

fn default_draft_templates() -> DraftTemplatesResponse {
    let mut diff = DiffRunConfig::default();
    let mut diff_spike = DiffSpikeRunConfig::default();
    let mut replay = ReplayRunConfig::default();
    apply_web_draft_defaults_to_diff(&mut diff);
    apply_web_draft_defaults_to_diff_spike(&mut diff_spike);
    apply_web_result_defaults_to_diff(&mut diff);
    apply_web_result_defaults_to_diff_spike(&mut diff_spike);
    apply_web_result_defaults_to_replay(&mut replay);
    DraftTemplatesResponse {
        diff,
        diff_spike,
        replay,
    }
}

fn web_default_extension_counts() -> BTreeMap<String, usize> {
    WEB_DEFAULT_RV64_SPIKE_EXTENSIONS
        .iter()
        .map(|extension| (extension.to_string(), WEB_DEFAULT_EXTENSION_COUNT))
        .collect()
}

fn apply_web_default_rv64_workload(testcase: &mut TestCaseConfig) {
    testcase.isa_base = ISABase::Rv64;
    testcase.float_extension = FloatExtension::FD;
    testcase.unaligned_access_required = Some(false);
    testcase.extension_counts = web_default_extension_counts();
    testcase.mem_size = 64;
    testcase.hart_config = HartConfig::Single;
    testcase
        .random_config
        .memory_access_config
        .memory_base_address_range = (0, 0);
    testcase
        .random_config
        .memory_access_config
        .memory_offset_immediate_range = (0, 16);
    testcase
        .random_config
        .memory_access_config
        .memory_base_register_number_ranges = (5, 6).into();
    testcase.random_config.lr_sc_execution_config = LrScExecutionConfig {
        store_conditional_scenarios: vec![
            StoreConditionalScenario::ConstrainedLoopEventuallySucceeds,
            StoreConditionalScenario::ForcedFailureByInterveningSc,
        ],
        eventuality_region: true,
        reservation_set_has_no_external_writers: true,
        trap_handlers_preserve_forced_failure: true,
        constrained_loop_retry_budget: Some(64),
        ..LrScExecutionConfig::default()
    };
    testcase
        .random_config
        .register_operand_config
        .integer_register_number_ranges = (8, 16).into();
    testcase
        .random_config
        .register_operand_config
        .record_only_integer_register_number_ranges = (17, 31).into();
    testcase
        .random_config
        .register_operand_config
        .floating_point_register_number_ranges = (13, 20).into();
    testcase
        .random_config
        .register_operand_config
        .vector_register_number_ranges = (0, 31).into();
    testcase
        .random_config
        .floating_point_execution_config
        .fflags_initial_values = vec![0, 1, 2, 4, 8, 16, 31];
    testcase
        .random_config
        .csr_selection_config
        .machine_csr_operands_enabled = true;
    testcase
        .random_config
        .csr_selection_config
        .floating_csr_operands_enabled = true;
}

fn apply_web_default_diff_runner(cfg: &mut riscv_fuzz_config::DiffConfig) {
    cfg.max_cases = WEB_DEFAULT_DIFF_CASES;
    cfg.max_reduction_rounds = WEB_DEFAULT_DIFF_REDUCTION_ROUNDS;
    cfg.history_dependent_diff_min_test_instructions =
        WEB_DEFAULT_DIFF_HISTORY_MIN_TEST_INSTRUCTIONS;
}

fn apply_web_default_diff_spike_runner(cfg: &mut riscv_fuzz_config::DiffSpikeConfig) {
    cfg.max_cases = WEB_DEFAULT_DIFF_CASES;
    cfg.max_reduction_rounds = WEB_DEFAULT_DIFF_REDUCTION_ROUNDS;
    cfg.history_dependent_diff_min_test_instructions =
        WEB_DEFAULT_DIFF_HISTORY_MIN_TEST_INSTRUCTIONS;
}

fn apply_web_draft_defaults_to_diff(cfg: &mut DiffRunConfig) {
    apply_web_default_rv64_workload(&mut cfg.testcase_config);
    apply_web_default_diff_runner(&mut cfg.runner.diff);
    cfg.cores.selected.clear();
    cfg.cores.concurrency = WEB_DEFAULT_TARGET_CONCURRENCY;
    cfg.cores.execution_timeout_seconds = WEB_DEFAULT_EXECUTION_TIMEOUT_SECONDS;
}

fn apply_web_draft_defaults_to_diff_spike(cfg: &mut DiffSpikeRunConfig) {
    apply_web_default_rv64_workload(&mut cfg.testcase_config);
    apply_web_default_diff_spike_runner(&mut cfg.runner.diff_spike);
    cfg.targets.reference_core = "spike".to_string();
    cfg.targets.selected.clear();
    cfg.targets.concurrency = WEB_DEFAULT_TARGET_CONCURRENCY;
    cfg.targets.execution_timeout_seconds = WEB_DEFAULT_EXECUTION_TIMEOUT_SECONDS;
}

fn apply_web_result_defaults_to_diff(cfg: &mut DiffRunConfig) {
    cfg.reporting.emit_execution_json = true;
    cfg.reporting.emit_execution_markdown = true;
    cfg.reporting.delete_successful_pass_artifacts = true;
    cfg.reporting.delete_successful_run_artifacts = true;
}

fn apply_web_result_defaults_to_diff_spike(cfg: &mut DiffSpikeRunConfig) {
    cfg.reporting.emit_execution_json = true;
    cfg.reporting.emit_execution_markdown = true;
    cfg.reporting.delete_successful_pass_artifacts = true;
    cfg.reporting.delete_successful_run_artifacts = true;
}

fn apply_web_result_defaults_to_replay(cfg: &mut ReplayRunConfig) {
    cfg.reporting.emit_execution_json = true;
    cfg.reporting.emit_execution_markdown = true;
    cfg.reporting.delete_successful_pass_artifacts = true;
    cfg.reporting.delete_successful_run_artifacts = true;
}

fn validate_web_run_config(config: &RunConfigDocument) -> Result<(), ApiError> {
    match config {
        RunConfigDocument::Diff(cfg) => {
            validate_diff_run_config(cfg).map_err(|error| ApiError::bad_request(error.to_string()))
        }
        RunConfigDocument::DiffSpike(cfg) => validate_diff_spike_run_config(cfg)
            .map_err(|error| ApiError::bad_request(error.to_string())),
        RunConfigDocument::Replay(cfg) => validate_replay_run_config(cfg)
            .map_err(|error| ApiError::bad_request(error.to_string())),
    }
}

fn normalized_required_name(name: &str) -> Result<String, ApiError> {
    let name = name.trim();
    if name.is_empty() {
        return Err(ApiError::bad_request("config name is required"));
    }
    Ok(name.to_string())
}

fn normalized_optional_text(value: Option<String>) -> Option<String> {
    value.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    })
}

async fn allocate_user_config_id(store: &ConfigStore, name: &str) -> Result<String, ApiError> {
    let base_slug = slugify(name);
    let base_slug = if base_slug.is_empty() {
        "config".to_string()
    } else {
        base_slug
    };
    for index in 0..1_000usize {
        let slug = if index == 0 {
            base_slug.clone()
        } else {
            format!("{base_slug}-{index}")
        };
        let id = slug;
        let path = user_config_path(store, &id)?;
        match fs::try_exists(&path).await {
            Ok(false) => return Ok(id),
            Ok(true) => continue,
            Err(error) => {
                return Err(ApiError::internal(format!(
                    "failed to check {}: {error}",
                    path.display()
                )));
            }
        }
    }
    Err(ApiError::internal("failed to allocate a unique config id"))
}

async fn read_user_config_record(
    store: &ConfigStore,
    config_id: &str,
) -> Result<StoredConfigRecord, ApiError> {
    let path = user_config_path(store, config_id)?;
    let raw = fs::read_to_string(&path)
        .await
        .map_err(|error| match error.kind() {
            std::io::ErrorKind::NotFound => {
                ApiError::not_found(format!("config `{config_id}` was not found"))
            }
            _ => ApiError::internal(format!("failed to read {}: {error}", path.display())),
        })?;
    parse_stored_config_record(&raw, &path)
}

async fn write_user_config_record(
    store: &ConfigStore,
    record: &StoredConfigRecord,
) -> Result<(), ApiError> {
    validate_web_run_config(&record.config)?;
    let path = user_config_path(store, &record.id)?;
    let raw =
        serde_json::to_vec_pretty(record).map_err(|error| ApiError::internal(error.to_string()))?;
    fs::write(&path, raw)
        .await
        .map_err(|error| ApiError::internal(format!("failed to write {}: {error}", path.display())))
}

fn parse_stored_config_record(raw: &str, path: &Path) -> Result<StoredConfigRecord, ApiError> {
    match serde_json::from_str::<StoredConfigRecord>(raw) {
        Ok(record) => Ok(record),
        Err(primary_error) => parse_current_record_without_discovery(raw)
            .or_else(|secondary_error| {
                serde_json::from_str::<LegacyStoredConfigRecord>(raw)
                    .map(legacy_record_to_current)
                    .map_err(|legacy_error| {
                        ApiError::internal(format!(
                            "failed to parse {} as current config ({primary_error}), current config without removed discovery fields ({secondary_error}), or legacy config ({legacy_error})",
                            path.display()
                        ))
                    })
            }),
    }
}

fn parse_current_record_without_discovery(raw: &str) -> Result<StoredConfigRecord, String> {
    let mut value: Value = serde_json::from_str(raw).map_err(|error| error.to_string())?;
    strip_removed_discovery_fields(&mut value);
    serde_json::from_value(value).map_err(|error| error.to_string())
}

fn strip_removed_discovery_fields(value: &mut Value) {
    let Some(document) = value.get_mut("config").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(kind) = document
        .get("kind")
        .and_then(Value::as_str)
        .map(str::to_owned)
    else {
        return;
    };
    let Some(config) = document.get_mut("config").and_then(Value::as_object_mut) else {
        return;
    };
    match kind.as_str() {
        "diff" => {
            if let Some(cores) = config.get_mut("cores").and_then(Value::as_object_mut) {
                cores.remove("discovery");
            }
        }
        "diff-spike" => {
            if let Some(targets) = config.get_mut("targets").and_then(Value::as_object_mut) {
                targets.remove("discovery");
            }
        }
        "replay" => {
            if let Some(runtime) = config.get_mut("runtime").and_then(Value::as_object_mut) {
                runtime.remove("discovery");
            }
        }
        _ => {}
    }
}

fn legacy_record_to_current(record: LegacyStoredConfigRecord) -> StoredConfigRecord {
    let kind = match record.experiment.runner.mode.as_deref() {
        Some("replay") => RunConfigDocument::Replay(ReplayRunConfig {
            replay: record.experiment.runner.replay.unwrap_or_default(),
            reporting: record.experiment.reporting,
            runtime: riscv_fuzz_config::ReplayRuntimeConfig {
                execution_timeout_seconds: record.experiment.cores.execution_timeout_seconds,
            },
        }),
        Some("diff_against_spike") | Some("diff_spike") => {
            RunConfigDocument::DiffSpike(DiffSpikeRunConfig {
                testcase_config: record.experiment.testcase_config,
                runner: riscv_fuzz_config::DiffSpikeRunnerOptions {
                    seed: record.experiment.runner.seed,
                    diff_spike: record.experiment.runner.diff_spike.unwrap_or_default(),
                },
                reporting: record.experiment.reporting,
                targets: riscv_fuzz_config::DiffSpikeTargetsConfig {
                    reference_core: "spike".to_string(),
                    selected: record.experiment.cores.selected,
                    concurrency: record.experiment.cores.concurrency,
                    execution_timeout_seconds: record.experiment.cores.execution_timeout_seconds,
                },
            })
        }
        Some("random_diff") | Some("diff") | None => {
            if record.experiment.runner.replay.is_some() {
                RunConfigDocument::Replay(ReplayRunConfig {
                    replay: record.experiment.runner.replay.unwrap_or_default(),
                    reporting: record.experiment.reporting,
                    runtime: riscv_fuzz_config::ReplayRuntimeConfig {
                        execution_timeout_seconds: record
                            .experiment
                            .cores
                            .execution_timeout_seconds,
                    },
                })
            } else if record.experiment.runner.diff_spike.is_some() {
                RunConfigDocument::DiffSpike(DiffSpikeRunConfig {
                    testcase_config: record.experiment.testcase_config,
                    runner: riscv_fuzz_config::DiffSpikeRunnerOptions {
                        seed: record.experiment.runner.seed,
                        diff_spike: record.experiment.runner.diff_spike.unwrap_or_default(),
                    },
                    reporting: record.experiment.reporting,
                    targets: riscv_fuzz_config::DiffSpikeTargetsConfig {
                        reference_core: "spike".to_string(),
                        selected: record.experiment.cores.selected,
                        concurrency: record.experiment.cores.concurrency,
                        execution_timeout_seconds: record
                            .experiment
                            .cores
                            .execution_timeout_seconds,
                    },
                })
            } else {
                RunConfigDocument::Diff(DiffRunConfig {
                    testcase_config: record.experiment.testcase_config,
                    runner: riscv_fuzz_config::DiffRunnerOptions {
                        seed: record.experiment.runner.seed,
                        diff: record.experiment.runner.diff.unwrap_or_default(),
                    },
                    reporting: record.experiment.reporting,
                    cores: riscv_fuzz_config::CoresConfig {
                        selected: record.experiment.cores.selected,
                        concurrency: record.experiment.cores.concurrency,
                        execution_timeout_seconds: record
                            .experiment
                            .cores
                            .execution_timeout_seconds,
                    },
                })
            }
        }
        Some(_) => RunConfigDocument::Diff(DiffRunConfig {
            testcase_config: record.experiment.testcase_config,
            runner: riscv_fuzz_config::DiffRunnerOptions {
                seed: record.experiment.runner.seed,
                diff: record.experiment.runner.diff.unwrap_or_default(),
            },
            reporting: record.experiment.reporting,
            cores: riscv_fuzz_config::CoresConfig {
                selected: record.experiment.cores.selected,
                concurrency: record.experiment.cores.concurrency,
                execution_timeout_seconds: record.experiment.cores.execution_timeout_seconds,
            },
        }),
    };

    StoredConfigRecord {
        id: slugify(&record.id),
        name: humanize_legacy_config_name(&record.name),
        description: record.description,
        created_at_ms: record.created_at_ms,
        updated_at_ms: record.updated_at_ms,
        config: kind,
    }
}

fn humanize_legacy_config_name(name: &str) -> String {
    name.replace("Random Diff", "Diff")
        .replace("Diff Against Spike", "Diff Spike")
}

async fn purge_imported_template_configs(store: &ConfigStore) -> Result<(), ApiError> {
    let mut entries = match fs::read_dir(&store.user_dir).await {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(ApiError::internal(format!(
                "failed to read user config directory {}: {error}",
                store.user_dir.display()
            )));
        }
    };

    while let Some(entry) = entries.next_entry().await.map_err(|error| {
        ApiError::internal(format!(
            "failed to read user config entry under {}: {error}",
            store.user_dir.display()
        ))
    })? {
        let path = entry.path();
        if !path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            continue;
        }
        let raw = fs::read_to_string(&path).await.map_err(|error| {
            ApiError::internal(format!("failed to read {}: {error}", path.display()))
        })?;
        let is_template = serde_json::from_str::<Value>(&raw)
            .ok()
            .and_then(|value| {
                value
                    .get("description")
                    .and_then(Value::as_str)
                    .map(|description| description == "Imported template")
            })
            .unwrap_or(false);
        if !is_template {
            continue;
        }
        fs::remove_file(&path).await.map_err(|error| {
            ApiError::internal(format!("failed to remove {}: {error}", path.display()))
        })?;
    }
    Ok(())
}

fn user_config_path(store: &ConfigStore, config_id: &str) -> Result<PathBuf, ApiError> {
    let slug = normalized_config_slug(config_id)?;
    Ok(store.user_dir.join(format!("{slug}.json")))
}

fn normalized_config_slug(config_id: &str) -> Result<String, ApiError> {
    let slug = config_id.strip_prefix("user:").unwrap_or(config_id).trim();
    safe_config_slug(slug)
}

fn safe_config_slug(slug: &str) -> Result<String, ApiError> {
    let slug = slug.trim();
    if slug.is_empty() || slug != slugify(slug) {
        return Err(ApiError::bad_request(
            "config id contains invalid characters",
        ));
    }
    Ok(slug.to_string())
}

fn parse_seed_template_config(
    stem: &str,
    raw: &str,
    path: &Path,
) -> Result<RunConfigDocument, ApiError> {
    if stem.contains("replay") {
        return parse_replay_run_config(raw)
            .map(RunConfigDocument::Replay)
            .map_err(|error| {
                ApiError::internal(format!(
                    "template config {} is invalid: {error}",
                    path.display()
                ))
            });
    }
    if stem.contains("diff_spike") {
        return parse_diff_spike_run_config(raw)
            .map(RunConfigDocument::DiffSpike)
            .map_err(|error| {
                ApiError::internal(format!(
                    "template config {} is invalid: {error}",
                    path.display()
                ))
            });
    }
    parse_diff_run_config(raw)
        .map(RunConfigDocument::Diff)
        .map_err(|error| {
            ApiError::internal(format!(
                "template config {} is invalid: {error}",
                path.display()
            ))
        })
}

fn diff_config_for_web_run(
    job_home: &Path,
    mut config: DiffRunConfig,
) -> Result<DiffRunConfig, ApiError> {
    apply_web_result_defaults_to_diff(&mut config);
    config.reporting.dedup.database_path = Some(job_home.join("dedup.jsonl"));
    validate_diff_run_config(&config).map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(config)
}

fn diff_spike_config_for_web_run(
    job_home: &Path,
    mut config: DiffSpikeRunConfig,
) -> Result<DiffSpikeRunConfig, ApiError> {
    apply_web_result_defaults_to_diff_spike(&mut config);
    config.reporting.dedup.database_path = Some(job_home.join("dedup.jsonl"));
    validate_diff_spike_run_config(&config)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(config)
}

fn replay_config_for_web_run(
    job_home: &Path,
    mut config: ReplayRunConfig,
) -> Result<ReplayRunConfig, ApiError> {
    apply_web_result_defaults_to_replay(&mut config);
    config.reporting.dedup.database_path = Some(job_home.join("dedup.jsonl"));
    validate_replay_run_config(&config)
        .map_err(|error| ApiError::bad_request(error.to_string()))?;
    Ok(config)
}

fn replay_config_from_source_job(job: &JobRecord) -> ReplayRunConfig {
    let mut replay = ReplayRunConfig::default();
    apply_web_result_defaults_to_replay(&mut replay);
    let Some(config_value) = job.request.get("config").cloned() else {
        return replay;
    };
    match job.kind.as_str() {
        "diff" => {
            if let Ok(cfg) = serde_json::from_value::<DiffRunConfig>(config_value) {
                replay.reporting = cfg.reporting;
                replay.runtime.execution_timeout_seconds = cfg.cores.execution_timeout_seconds;
            }
        }
        "diff-spike" => {
            if let Ok(cfg) = serde_json::from_value::<DiffSpikeRunConfig>(config_value) {
                replay.reporting = cfg.reporting;
                replay.runtime.execution_timeout_seconds = cfg.targets.execution_timeout_seconds;
            }
        }
        "replay" => {
            if let Ok(cfg) = serde_json::from_value::<ReplayRunConfig>(config_value) {
                replay = cfg;
            }
        }
        _ => {}
    }
    replay
}

async fn artifact_root_for_job(state: &AppState, job_id: &str) -> Result<PathBuf, ApiError> {
    let jobs = state.jobs.read().await;
    let job = jobs
        .get(job_id)
        .ok_or_else(|| ApiError::not_found(format!("job `{job_id}` was not found")))?;
    Ok(job
        .artifact_root
        .clone()
        .or_else(|| job.run_root.clone())
        .unwrap_or_else(|| job.job_home.clone()))
}

async fn job_result_root(job: &JobRecord) -> Result<Option<PathBuf>, ApiError> {
    let Some(root) = job_result_root_candidate(job) else {
        return Ok(None);
    };
    match fs::canonicalize(&root).await {
        Ok(root) if root.is_dir() => Ok(Some(root)),
        Ok(_) => Ok(None),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(ApiError::internal(format!(
            "failed to stat job result root {}: {error}",
            root.display()
        ))),
    }
}

fn job_result_root_candidate(job: &JobRecord) -> Option<PathBuf> {
    job.artifact_root
        .clone()
        .or_else(|| job.run_root.clone())
        .or_else(|| Some(job.job_home.clone()))
}

#[derive(Default)]
struct AggregatedJobResult {
    overview: Option<Value>,
    sections: Vec<ResultSection>,
    execution_reports: Vec<ExecutionReportSection>,
    replay_candidates: Vec<ReplayCandidate>,
    timeline_candidates: Vec<TimelineCandidate>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResultAggregationMode {
    Full,
    Summary,
}

fn build_job_result_view(
    root: &Path,
    kind: &str,
    mode: ResultAggregationMode,
) -> Result<AggregatedJobResult, ApiError> {
    let mut files = Vec::new();
    collect_json_files(root, &mut files)?;
    files.sort();

    let mut aggregated = AggregatedJobResult::default();
    for path in files {
        let relative = path
            .strip_prefix(root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        let file_name = file_name_string(&path);

        if file_name == "execution_output.json" {
            aggregated.timeline_candidates.push(TimelineCandidate {
                id: relative.clone(),
                title: timeline_candidate_title(&relative),
            });
            continue;
        }
        if file_name == "testcase.json" {
            aggregated.replay_candidates.push(ReplayCandidate {
                id: relative.clone(),
                title: replay_candidate_title(&relative),
                group_id: replay_candidate_group_id(&relative),
            });
            if let Some(section) = testcase_result_section(
                &path,
                &relative,
                matches!(mode, ResultAggregationMode::Full),
            )? {
                aggregated.sections.push(section);
            }
            continue;
        }

        if file_name == "execution_report.json" {
            if let Some(report) = load_execution_report_section(
                &path,
                &relative,
                matches!(mode, ResultAggregationMode::Full),
            )? {
                aggregated.execution_reports.push(report);
            }
            continue;
        }

        let Ok(raw) = std::fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let value = sanitize_result_value(value);
        let report_type = value
            .get("report_type")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        if report_type.is_empty() {
            continue;
        }

        let is_primary = file_name == primary_result_file_name(kind);
        if is_primary {
            aggregated.overview = Some(value.clone());
        }

        if is_primary {
            continue;
        }

        let include_full_data = matches!(mode, ResultAggregationMode::Full);
        let (value, detail_available) = if include_full_data {
            (value, false)
        } else {
            summarize_result_section_value(&report_type, value)
        };

        aggregated.sections.push(section_from_value(
            &relative,
            report_type,
            value,
            include_full_data,
            detail_available,
        ));
    }

    aggregated.sections.sort_by(|left, right| {
        result_stage_rank(&left.stage)
            .cmp(&result_stage_rank(&right.stage))
            .then_with(|| left.id.cmp(&right.id))
    });
    aggregated
        .execution_reports
        .sort_by(|left, right| left.title.cmp(&right.title));
    aggregated
        .replay_candidates
        .sort_by(|left, right| left.title.cmp(&right.title));
    aggregated
        .timeline_candidates
        .sort_by(|left, right| left.title.cmp(&right.title));

    if aggregated.overview.is_none() {
        aggregated.overview = aggregated
            .sections
            .iter()
            .find(|section| section.report_type == "final_diff_summary")
            .map(|section| section.data.clone())
            .or_else(|| {
                aggregated
                    .sections
                    .first()
                    .map(|section| section.data.clone())
            });
    }

    Ok(aggregated)
}

fn testcase_result_section(
    path: &Path,
    relative: &str,
    include_rows: bool,
) -> Result<Option<ResultSection>, ApiError> {
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(_) => return Ok(None),
    };
    let testcase = match serde_json::from_str::<GeneratedTestCase>(&raw) {
        Ok(testcase) => testcase,
        Err(_) => return Ok(None),
    };
    let mut data = serde_json::json!({
        "schema_version": 1,
        "report_type": "testcase",
        "core_ids": testcase.impl_refs(),
        "isa_base": testcase.config.isa_base,
        "hart_count": testcase.config.hart_count(),
        "init_instruction_count": testcase.init_traceable_len(),
        "test_instruction_count": testcase.test_traceable_len(),
        "extension_counts": testcase.config.extension_counts,
        "float_extension": testcase.config.float_extension,
        "unaligned_access_required": testcase.config.unaligned_access_required,
        "seed": testcase.config.seed,
    });
    if include_rows {
        let mut rows = Vec::with_capacity(testcase.test_traceable_len());
        for test_index in 0..testcase.test_traceable_len() {
            rows.push(serde_json::json!({
                "phase": "test",
                "test_index": test_index,
                "hart_id": testcase.hart_for_test_index(test_index),
                "instruction": testcase.traceable_test_instruction_at(test_index).unwrap_or_else(|| "-".to_string()),
            }));
        }
        data["rows"] = Value::Array(rows);
    }
    Ok(Some(ResultSection {
        id: relative.to_string(),
        title: report_title(relative, "testcase"),
        report_type: "testcase".to_string(),
        stage: report_stage(relative, "testcase"),
        data,
        detail_available: !include_rows,
        summary_only: !include_rows,
    }))
}

#[derive(Debug, Deserialize)]
struct ExecutionReportSummaryFile {
    #[allow(dead_code)]
    schema_version: Option<u64>,
    #[allow(dead_code)]
    report_type: Option<String>,
    core_id: Option<String>,
    isa_base: Option<String>,
    summary: Option<Value>,
    perf: Option<Value>,
}

fn load_execution_report_section(
    path: &Path,
    relative: &str,
    include_rows: bool,
) -> Result<Option<ExecutionReportSection>, ApiError> {
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(_) => return Ok(None),
    };
    if include_rows {
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            return Ok(None);
        };
        let value = sanitize_result_value(value);
        let Some(report_type) = value.get("report_type").and_then(Value::as_str) else {
            return Ok(None);
        };
        if report_type != "execution_report" {
            return Ok(None);
        }
        return Ok(Some(ExecutionReportSection {
            id: relative.to_string(),
            title: execution_report_title(relative, &value),
            core_id: value
                .get("core_id")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            isa_base: value
                .get("isa_base")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            data: value,
            detail_available: false,
            summary_only: false,
        }));
    }

    let Ok(summary) = serde_json::from_str::<ExecutionReportSummaryFile>(&raw) else {
        return Ok(None);
    };
    let core_id = summary.core_id.unwrap_or_else(|| "unknown".to_string());
    let isa_base = summary.isa_base.unwrap_or_else(|| "unknown".to_string());
    let data = serde_json::json!({
        "schema_version": 1,
        "report_type": "execution_report",
        "core_id": core_id,
        "isa_base": isa_base,
        "summary": summary.summary,
        "perf": summary.perf,
    });
    Ok(Some(ExecutionReportSection {
        id: relative.to_string(),
        title: execution_report_title(relative, &data),
        core_id,
        isa_base,
        data,
        detail_available: true,
        summary_only: true,
    }))
}

fn load_result_section(
    path: &Path,
    relative: &str,
    include_full_data: bool,
) -> Result<Option<ResultSection>, ApiError> {
    if file_name_string(path) == "testcase.json" {
        return testcase_result_section(path, relative, include_full_data);
    }
    let raw = match std::fs::read_to_string(path) {
        Ok(raw) => raw,
        Err(_) => return Ok(None),
    };
    let Ok(value) = serde_json::from_str::<Value>(&raw) else {
        return Ok(None);
    };
    let value = sanitize_result_value(value);
    let Some(report_type) = value.get("report_type").and_then(Value::as_str) else {
        return Ok(None);
    };
    if report_type == "execution_report" {
        return Ok(None);
    }
    let report_type = report_type.to_string();
    let (value, detail_available) = if include_full_data {
        (value, false)
    } else {
        summarize_result_section_value(&report_type, value)
    };
    Ok(Some(section_from_value(
        relative,
        report_type,
        value,
        include_full_data,
        detail_available,
    )))
}

fn section_from_value(
    relative: &str,
    report_type: String,
    value: Value,
    include_full_data: bool,
    detail_available: bool,
) -> ResultSection {
    ResultSection {
        id: relative.to_string(),
        title: result_section_title(relative, &report_type, &value),
        report_type: report_type.clone(),
        stage: report_stage(relative, &report_type),
        data: value,
        detail_available,
        summary_only: !include_full_data && detail_available,
    }
}

fn summarize_result_section_value(report_type: &str, value: Value) -> (Value, bool) {
    let mut value = sanitize_result_value(value);
    let Some(object) = value.as_object_mut() else {
        return (value, false);
    };

    let mut detail_available = false;

    if let Some(differences) = object.remove("differences") {
        let difference_count = match &differences {
            Value::Array(items) => items.len(),
            _ => 0,
        };
        object.insert(
            "difference_count".to_string(),
            Value::from(difference_count),
        );
        if difference_count > 0 {
            detail_available = true;
        }
    }

    if let Some(observations) = object.remove("observations") {
        let observation_count = match &observations {
            Value::Array(items) => items.len(),
            _ => 0,
        };
        object.insert(
            "observation_count".to_string(),
            Value::from(observation_count),
        );
        if observation_count > 0 {
            detail_available = true;
        }
    }

    if let Some(register_probes) = object.get("register_probes") {
        let register_probe_count = match register_probes {
            Value::Array(items) => items.len(),
            _ => 0,
        };
        object.insert(
            "register_probe_count".to_string(),
            Value::from(register_probe_count),
        );
        if register_probe_count > SUMMARY_INLINE_PROBE_LIST_LIMIT {
            object.remove("register_probes");
            detail_available = true;
        }
    }

    if let Some(memory_probes) = object.get("memory_probes") {
        let memory_probe_count = match memory_probes {
            Value::Array(items) => items.len(),
            _ => 0,
        };
        object.insert(
            "memory_probe_count".to_string(),
            Value::from(memory_probe_count),
        );
        if memory_probe_count > SUMMARY_INLINE_PROBE_LIST_LIMIT {
            object.remove("memory_probes");
            detail_available = true;
        }
    }

    if report_type == "execution_state" {
        detail_available = false;
    }

    (value, detail_available)
}

fn result_section_title(relative: &str, report_type: &str, value: &Value) -> String {
    if report_type == "observation_probe" {
        let prefix = pass_prefix(relative);
        let scope = scope_prefix(relative);
        let base = observation_probe_outcome_label(value);
        return match (scope, prefix) {
            (Some(scope), Some(prefix)) => format!("{scope} · {prefix} · {base}"),
            (Some(scope), None) => format!("{scope} · {base}"),
            (None, Some(prefix)) => format!("{prefix} · {base}"),
            (None, None) => base,
        };
    }
    report_title(relative, report_type)
}

fn observation_probe_outcome_label(value: &Value) -> String {
    match value
        .get("outcome")
        .and_then(|outcome| outcome.get("kind"))
        .and_then(Value::as_str)
    {
        Some("confirmed") => "真实差异".to_string(),
        Some("refuted") => "日志差异".to_string(),
        Some("mismatch_disappeared") => "探针敏感差异".to_string(),
        Some("inconclusive") => "待确认差异".to_string(),
        _ => "差异性质判定".to_string(),
    }
}

async fn collect_related_timeline_jobs(
    state: &AppState,
    source_job_id: &str,
) -> Result<Vec<RelatedTimelineJob>, ApiError> {
    let jobs = state.jobs.read().await;
    let mut timelines = jobs
        .values()
        .filter(|job| {
            job.kind == "render-timeline"
                && job
                    .request
                    .get("source_job_id")
                    .and_then(Value::as_str)
                    .is_some_and(|value| value == source_job_id)
        })
        .cloned()
        .collect::<Vec<_>>();
    drop(jobs);

    timelines.sort_by(|left, right| right.created_at_ms.cmp(&left.created_at_ms));
    let mut result = Vec::with_capacity(timelines.len());
    for job in timelines {
        let result_json = if let Some(path) = &job.output_file {
            match fs::read_to_string(path).await {
                Ok(raw) => serde_json::from_str(&raw).ok().map(sanitize_result_value),
                Err(_) => None,
            }
        } else {
            None
        };
        result.push(RelatedTimelineJob {
            job_id: job.id.clone(),
            status: job.status,
            title: format!("Timeline {}", job.id),
            result: result_json,
        });
    }
    Ok(result)
}

fn primary_result_file_name(kind: &str) -> &'static str {
    match kind {
        "diff" | "diff-spike" | "replay" => "final_report.json",
        "generate" => "generation_summary.json",
        "plugin-doctor" => "plugin_doctor.json",
        "plugin-catalog" => "plugin_catalog.json",
        "render-timeline" => "execution_timeline.json",
        _ => "final_report.json",
    }
}

fn report_title(relative: &str, report_type: &str) -> String {
    let prefix = pass_prefix(relative);
    let scope = scope_prefix(relative);
    let base = match report_type {
        "final_diff_summary" => "Final Summary",
        "execution_state" => "Execution Summary",
        "exception_removal" => "Exception Trigger Filter",
        "exception_trigger" => "Exception Trigger Diff",
        "exception_cause" => "Exception Cause Diff",
        "write_removal" => "Write Removal",
        "single_instruction_diff" => "Single-Instruction Diff",
        "single_instruction_diff_failure" => "Single-Instruction Diff Failure",
        "history_dependent_diff" => "History-Dependent Diff",
        "history_dependent_diff_failure" => "History-Dependent Diff Failure",
        "history_candidate" => "History Candidate",
        "observation_probe" => "Observation Probe",
        "testcase" => "Testcase",
        "generation_summary" => "Generation Summary",
        "multicore_sync_experiment_summary" => "Multicore Sync Summary",
        "timeline_render_summary" => "Timeline Summary",
        other => &humanize_config_name(other),
    };
    match (scope, prefix) {
        (Some(scope), Some(prefix)) => format!("{scope} · {prefix} · {base}"),
        (Some(scope), None) => format!("{scope} · {base}"),
        (None, Some(prefix)) => format!("{prefix} · {base}"),
        (None, None) => base.to_string(),
    }
}

fn execution_report_title(relative: &str, value: &Value) -> String {
    let core_id = value
        .get("core_id")
        .and_then(Value::as_str)
        .unwrap_or("core");
    match (scope_prefix(relative), pass_prefix(relative)) {
        (Some(scope), Some(prefix)) => format!("{scope} · {prefix} · {core_id}"),
        (Some(scope), None) => format!("{scope} · {core_id}"),
        (None, Some(prefix)) => format!("{prefix} · {core_id}"),
        (None, None) => core_id.to_string(),
    }
}

fn timeline_candidate_title(relative: &str) -> String {
    let label = relative
        .trim_end_matches("/execution_output.json")
        .rsplit('/')
        .next()
        .unwrap_or("execution");
    match (scope_prefix(relative), pass_prefix(relative)) {
        (Some(scope), Some(prefix)) => format!("{scope} · {prefix} · {label} timeline"),
        (Some(scope), None) => format!("{scope} · {label} timeline"),
        (None, Some(prefix)) => format!("{prefix} · {label} timeline"),
        (None, None) => format!("{label} timeline"),
    }
}

fn replay_candidate_title(relative: &str) -> String {
    let label = relative.trim_end_matches("/testcase.json");
    let last = label.rsplit('/').next().unwrap_or("testcase");
    let local = if last.starts_with("pass_") {
        None
    } else {
        Some(humanize_config_name(last))
    };
    match (scope_prefix(relative), pass_prefix(relative), local) {
        (Some(scope), Some(prefix), Some(local)) => format!("{scope} · {prefix} · {local} replay"),
        (Some(scope), Some(prefix), None) => format!("{scope} · {prefix} replay"),
        (Some(scope), None, Some(local)) => format!("{scope} · {local} replay"),
        (Some(scope), None, None) => format!("{scope} replay"),
        (None, Some(prefix), Some(local)) => format!("{prefix} · {local} replay"),
        (None, Some(prefix), None) => format!("{prefix} replay"),
        (None, None, Some(local)) => format!("{local} replay"),
        (None, None, None) => "Replay".to_string(),
    }
}

fn replay_candidate_group_id(relative: &str) -> Option<String> {
    let prefix = relative.strip_suffix("/testcase.json")?;
    if prefix.is_empty() {
        return None;
    }
    Some(format!("group:{prefix}"))
}

fn pass_prefix(relative: &str) -> Option<String> {
    let pass_segment = relative
        .split('/')
        .find(|segment| segment.starts_with("pass_"))?;
    let number = pass_segment.strip_prefix("pass_")?;
    let index = number.parse::<usize>().ok()?;
    Some(format!("Pass {}", index))
}

fn scope_prefix(relative: &str) -> Option<String> {
    let components = relative.split('/').collect::<Vec<_>>();
    if components.len() <= 1 {
        return None;
    }
    let Some(pass_index) = components
        .iter()
        .position(|segment| segment.starts_with("pass_"))
    else {
        let scope = components
            .iter()
            .take(components.len().saturating_sub(1))
            .copied()
            .filter(|segment| !segment.is_empty())
            .collect::<Vec<_>>();
        return (!scope.is_empty()).then(|| {
            scope
                .into_iter()
                .map(humanize_config_name)
                .collect::<Vec<_>>()
                .join(" / ")
        });
    };

    if pass_index == 0 {
        return None;
    }

    let scope = components
        .iter()
        .take(pass_index)
        .copied()
        .filter(|segment| !segment.is_empty())
        .collect::<Vec<_>>();
    (!scope.is_empty()).then(|| {
        scope
            .into_iter()
            .map(humanize_config_name)
            .collect::<Vec<_>>()
            .join(" / ")
    })
}

fn report_stage(relative: &str, report_type: &str) -> String {
    if report_type == "final_diff_summary" {
        return "final".to_string();
    }
    if report_type == "execution_report" {
        return "execution".to_string();
    }
    if report_type == "testcase" {
        return "testcase".to_string();
    }
    if relative.contains("history_dependent_diff")
        || relative.contains("write_history")
        || relative.contains("single_instruction_diff")
        || report_type == "history_candidate"
        || report_type == "observation_probe"
    {
        return "localization".to_string();
    }
    if relative.contains("pass_") && report_type == "execution_state" {
        return "pass".to_string();
    }
    if report_type.contains("exception") || report_type.contains("write") {
        return "difference".to_string();
    }
    "other".to_string()
}

fn result_stage_rank(stage: &str) -> usize {
    match stage {
        "final" => 0,
        "pass" => 1,
        "testcase" => 2,
        "difference" => 3,
        "localization" => 4,
        "execution" => 5,
        _ => 10,
    }
}

fn collect_json_files(root: &Path, files: &mut Vec<PathBuf>) -> Result<(), ApiError> {
    if files.len() >= MAX_ARTIFACT_ENTRIES {
        return Ok(());
    }
    let entries = std::fs::read_dir(root)
        .map_err(|error| ApiError::not_found(format!("failed to read result directory: {error}")))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| ApiError::not_found(format!("failed to read result entry: {error}")))?;

    for entry in entries {
        if files.len() >= MAX_ARTIFACT_ENTRIES {
            break;
        }
        let path = entry.path();
        if path
            .file_name()
            .and_then(OsStr::to_str)
            .is_some_and(|name| name.starts_with('.'))
        {
            continue;
        }
        let metadata = entry.metadata().map_err(|error| {
            ApiError::not_found(format!("failed to read result metadata: {error}"))
        })?;
        if metadata.is_dir() {
            collect_json_files(&path, files)?;
        } else if path
            .extension()
            .and_then(OsStr::to_str)
            .is_some_and(|ext| ext.eq_ignore_ascii_case("json"))
        {
            files.push(path);
        }
    }
    Ok(())
}

async fn resolve_artifact_path(root: &Path, relative: &str) -> Result<PathBuf, ApiError> {
    let relative_path = Path::new(relative);
    if relative_path.components().any(|component| {
        matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        )
    }) {
        return Err(ApiError::bad_request(
            "artifact path must be relative and cannot contain ..",
        ));
    }
    let root_canonical = fs::canonicalize(root).await.map_err(|error| {
        ApiError::not_found(format!(
            "artifact root {} does not exist: {error}",
            root.display()
        ))
    })?;
    let full_path = root.join(relative_path);
    let full_canonical = fs::canonicalize(&full_path).await.map_err(|error| {
        ApiError::not_found(format!(
            "artifact path {} does not exist: {error}",
            full_path.display()
        ))
    })?;
    if !full_canonical.starts_with(&root_canonical) {
        return Err(ApiError::bad_request("artifact path escapes its root"));
    }
    Ok(full_canonical)
}

fn plugin_summary(plugin: RegisteredPlugin) -> PluginSummary {
    let doctor_report = normalize_doctor_report(plugin.doctor_report);
    let doctor_counts = plugin_doctor_counts(&doctor_report);
    let rv32 = plugin.metadata.isa_profiles.for_isa(ISABase::Rv32);
    let rv64 = plugin.metadata.isa_profiles.for_isa(ISABase::Rv64);
    let metadata = PluginMetadataSummary {
        rv32: isa_profile_summary(rv32),
        rv64: isa_profile_summary(rv64),
        program_mem_range: plugin.metadata.program_mem_range,
        strict_multihart_facts: plugin.metadata.strict_multihart_facts.clone(),
    };
    PluginSummary {
        core_id: plugin.core_id,
        capabilities: plugin_capability_summaries(rv32, rv64, &doctor_report),
        metadata,
        doctor_report,
        doctor_counts,
    }
}

fn isa_profile_summary(profile: &IsaExecutionProfile) -> IsaProfileSummary {
    let coverage_modes = [CoverageMode::Off, CoverageMode::Light, CoverageMode::Full]
        .into_iter()
        .filter(|mode| profile.supports_coverage_mode(*mode))
        .collect();
    IsaProfileSummary {
        supported: profile.supported,
        supports_dual_hart: profile.effective_max_hart_count() >= 2,
        max_hart_count: profile.effective_max_hart_count(),
        coverage_modes,
        aligned_access: profile.unaligned_access_support.aligned,
        unaligned_access: profile.unaligned_access_support.unaligned,
        max_float_extension: format!("{:?}", profile.max_float_extension()),
        extensions: isa_extension_names(&profile.extensions),
    }
}

fn isa_extension_names(extensions: &riscv_fuzz_plugin_api::IsaExtensions) -> Vec<String> {
    match extensions {
        riscv_fuzz_plugin_api::IsaExtensions::Rv32(values) => values
            .iter()
            .map(|extension| format!("{extension:?}"))
            .collect(),
        riscv_fuzz_plugin_api::IsaExtensions::Rv64(values) => values
            .iter()
            .map(|extension| format!("{extension:?}"))
            .collect(),
    }
}

fn plugin_doctor_counts(report: &PluginDoctorReport) -> PluginDoctorCounts {
    let mut counts = PluginDoctorCounts {
        pass: 0,
        disabled: 0,
        unsupported: 0,
        warn: 0,
        fail: 0,
    };
    for check in &report.checks {
        match check.status {
            PluginDoctorStatus::Pass => counts.pass += 1,
            PluginDoctorStatus::Disabled => counts.disabled += 1,
            PluginDoctorStatus::Unsupported => counts.unsupported += 1,
            PluginDoctorStatus::Warn => counts.warn += 1,
            PluginDoctorStatus::Fail => counts.fail += 1,
        }
    }
    counts
}

fn normalize_doctor_report(mut report: PluginDoctorReport) -> PluginDoctorReport {
    for check in &mut report.checks {
        check.status = normalize_doctor_status(check);
    }
    report
}

fn normalize_doctor_status(check: &riscv_fuzz_plugin_api::PluginDoctorCheck) -> PluginDoctorStatus {
    if matches!(check.status, PluginDoctorStatus::Disabled)
        && check.value.eq_ignore_ascii_case("unsupported")
    {
        return PluginDoctorStatus::Unsupported;
    }
    check.status
}

fn plugin_capability_summaries(
    rv32: &IsaExecutionProfile,
    rv64: &IsaExecutionProfile,
    doctor_report: &PluginDoctorReport,
) -> Vec<PluginCapabilitySummary> {
    vec![
        isa_capability_summary("rv32", "RV32", rv32, doctor_report),
        isa_capability_summary("rv64", "RV64", rv64, doctor_report),
        alignment_capability_summary("aligned", "Aligned", rv32, rv64, doctor_report, false),
        alignment_capability_summary("unaligned", "Unaligned", rv32, rv64, doctor_report, true),
        coverage_capability_summary(
            "coverage_off",
            "Coverage Off",
            rv32,
            rv64,
            doctor_report,
            CoverageMode::Off,
        ),
        coverage_capability_summary(
            "coverage_light",
            "Coverage Light",
            rv32,
            rv64,
            doctor_report,
            CoverageMode::Light,
        ),
        coverage_capability_summary(
            "coverage_full",
            "Coverage Full",
            rv32,
            rv64,
            doctor_report,
            CoverageMode::Full,
        ),
    ]
}

fn isa_capability_summary(
    key: &str,
    label: &str,
    profile: &IsaExecutionProfile,
    doctor_report: &PluginDoctorReport,
) -> PluginCapabilitySummary {
    let supported = profile.supported;
    let enabled_check = doctor_report
        .checks
        .iter()
        .find(|check| is_enabled_check(check) && check.label.starts_with(key));
    let disabled_check = doctor_report
        .checks
        .iter()
        .find(|check| !is_enabled_check(check) && check.label.starts_with(key));
    capability_summary_from_checks(
        key.to_string(),
        label.to_string(),
        supported,
        enabled_check,
        disabled_check,
        if supported {
            format!("{label} is supported by plugin metadata but no runtime binding is enabled")
        } else {
            format!("{label} is not advertised by this plugin")
        },
    )
}

fn alignment_capability_summary(
    key: &str,
    label: &str,
    rv32: &IsaExecutionProfile,
    rv64: &IsaExecutionProfile,
    doctor_report: &PluginDoctorReport,
    allow_unaligned: bool,
) -> PluginCapabilitySummary {
    let supported = [rv32, rv64].into_iter().any(|profile| {
        if allow_unaligned {
            profile.supports_alignment_mode(riscv_fuzz_plugin_api::AlignmentMode::AllowUnaligned)
        } else {
            profile.supports_alignment_mode(riscv_fuzz_plugin_api::AlignmentMode::RequireAligned)
        }
    });
    let enabled_check = doctor_report.checks.iter().find(|check| {
        is_enabled_check(check)
            && (check.label.starts_with("rv32") || check.label.starts_with("rv64"))
    });
    let disabled_check = doctor_report.checks.iter().find(|check| {
        !is_enabled_check(check)
            && (check.label.starts_with("rv32") || check.label.starts_with("rv64"))
    });
    capability_summary_from_checks(
        key.to_string(),
        label.to_string(),
        supported,
        enabled_check,
        disabled_check,
        if supported {
            format!("{label} is supported, but no runnable provider binary is enabled")
        } else {
            format!("{label} access is not supported by this plugin")
        },
    )
}

fn coverage_capability_summary(
    key: &str,
    label: &str,
    rv32: &IsaExecutionProfile,
    rv64: &IsaExecutionProfile,
    doctor_report: &PluginDoctorReport,
    mode: CoverageMode,
) -> PluginCapabilitySummary {
    let supported = [rv32, rv64]
        .into_iter()
        .any(|profile| profile.supports_coverage_mode(mode));
    let needle = format!("coverage={}", coverage_mode_slug(mode));
    let enabled_check = doctor_report
        .checks
        .iter()
        .find(|check| is_enabled_check(check) && check.label.contains(&needle));
    let disabled_check = doctor_report
        .checks
        .iter()
        .find(|check| !is_enabled_check(check) && check.label.contains(&needle));
    capability_summary_from_checks(
        key.to_string(),
        label.to_string(),
        supported,
        enabled_check,
        disabled_check,
        if supported {
            format!("{label} is supported, but its runtime binding is not enabled")
        } else {
            format!("{label} is not supported by this plugin")
        },
    )
}

fn capability_summary_from_checks(
    key: String,
    label: String,
    supported: bool,
    enabled_check: Option<&riscv_fuzz_plugin_api::PluginDoctorCheck>,
    disabled_check: Option<&riscv_fuzz_plugin_api::PluginDoctorCheck>,
    fallback_reason: String,
) -> PluginCapabilitySummary {
    if !supported {
        return PluginCapabilitySummary {
            key,
            label,
            state: PluginCapabilityState::Unsupported,
            supported: false,
            enabled: false,
            reason: fallback_reason,
        };
    }

    if let Some(check) = enabled_check {
        return PluginCapabilitySummary {
            key,
            label,
            state: PluginCapabilityState::Enabled,
            supported: true,
            enabled: true,
            reason: check.note.clone(),
        };
    }

    PluginCapabilitySummary {
        key,
        label,
        state: PluginCapabilityState::Disabled,
        supported: true,
        enabled: false,
        reason: disabled_check
            .map(|check| check.note.clone())
            .unwrap_or(fallback_reason),
    }
}

fn is_enabled_check(check: &riscv_fuzz_plugin_api::PluginDoctorCheck) -> bool {
    matches!(
        check.status,
        PluginDoctorStatus::Pass | PluginDoctorStatus::Warn
    )
}

fn coverage_mode_slug(mode: CoverageMode) -> &'static str {
    match mode {
        CoverageMode::Off => "off",
        CoverageMode::Light => "light",
        CoverageMode::Full => "full",
    }
}

fn job_status_overview(job: &JobRecord) -> Value {
    serde_json::json!({
        "id": job.id,
        "kind": job.kind,
        "status": job.status,
        "created_at_ms": job.created_at_ms,
        "updated_at_ms": job.updated_at_ms,
        "started_at_ms": job.started_at_ms,
        "finished_at_ms": job.finished_at_ms,
        "message": job.message,
        "exit_code": job.exit_code,
        "event_count": job.events.len(),
    })
}

fn job_list_entry(job: &JobRecord) -> JobListEntry {
    JobListEntry {
        id: job.id.clone(),
        kind: job.kind.clone(),
        status: job.status,
        created_at_ms: job.created_at_ms,
        updated_at_ms: job.updated_at_ms,
        started_at_ms: job.started_at_ms,
        finished_at_ms: job.finished_at_ms,
        message: job.message.clone(),
        exit_code: job.exit_code,
        event_count: job.events.len(),
    }
}

fn sanitize_result_value(value: Value) -> Value {
    match value {
        Value::Array(items) => Value::Array(items.into_iter().map(sanitize_result_value).collect()),
        Value::Object(map) => {
            let filtered = map
                .into_iter()
                .filter(|(key, _)| !is_internal_result_key(key))
                .map(|(key, value)| (key, sanitize_result_value(value)))
                .collect();
            Value::Object(filtered)
        }
        other => other,
    }
}

fn is_internal_result_key(key: &str) -> bool {
    matches!(
        key,
        "markdown_path"
            | "database_path"
            | "first_seen_run_root"
            | "first_seen_report_path"
            | "input_execution_output"
            | "output_svg"
            | "summary_json"
            | "run_dir"
            | "paths"
    ) || key.ends_with("_path")
        || key.ends_with("_paths")
        || key.ends_with("_root")
}

fn slugify(input: &str) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

fn humanize_config_name(input: &str) -> String {
    input
        .split(['_', '-'])
        .filter(|part| !part.is_empty())
        .map(|part| {
            let upper = part.to_ascii_uppercase();
            if matches!(upper.as_str(), "RV32" | "RV64" | "ISA") {
                upper
            } else {
                let mut chars = part.chars();
                match chars.next() {
                    Some(first) => first.to_ascii_uppercase().to_string() + chars.as_str(),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn file_name_string(path: &Path) -> String {
    path.file_name()
        .and_then(OsStr::to_str)
        .unwrap_or_default()
        .to_string()
}

fn now_ms() -> u128 {
    system_time_ms(SystemTime::now()).unwrap_or_default()
}

fn system_time_ms(time: SystemTime) -> Option<u128> {
    time.duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis())
        .ok()
}
