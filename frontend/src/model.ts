export const SERVICE_PASSWORD_STORAGE_KEY = 'riscv-fuzz-web-password'
export const SERVICE_PASSWORD_HEADER = 'x-riscv-fuzz-password'

export type PageKey = 'plugins' | 'configs' | 'run' | 'jobs' | 'results'
export type CoverageMode = 'off' | 'light' | 'full'
export type JobStatus = 'queued' | 'running' | 'passed' | 'failed' | 'cancelled'
export type LegacyRunnerMode = 'replay' | 'diff' | 'diff_spike'
export type RunKind = 'diff' | 'diff-spike' | 'replay'
export type IsaBase = 'Rv32' | 'Rv64'
export type FloatExtension = 'none' | 'f' | 'fd'
export type PasswordUpdateMode = 'keep' | 'clear' | 'set'

export type JsonValue = any

export class ApiRequestError extends Error {
  status: number

  constructor(status: number, message: string) {
    super(message)
    this.name = 'ApiRequestError'
    this.status = status
  }
}

export interface MemoryAccessConfig {
  memory_base_address_range: [number, number]
  memory_offset_immediate_range: [number, number]
  memory_base_register_number_range: [number, number]
}

export interface RegisterOperandConfig {
  integer_register_number_range: [number, number]
  floating_point_register_number_range: [number, number]
  vector_register_number_range: [number, number]
}

export interface CsrSelectionConfig {
  machine_csr_operands_enabled: boolean
  supervisor_csr_operands_enabled: boolean
  hypervisor_csr_operands_enabled: boolean
  virtual_supervisor_csr_operands_enabled: boolean
  rnmi_csr_operands_enabled: boolean
  floating_csr_operands_enabled: boolean
  vector_csr_operands_enabled: boolean
  debug_csr_operands_enabled: boolean
}

export interface RandomConfig {
  memory_access_config: MemoryAccessConfig
  register_operand_config: RegisterOperandConfig
  append_fflags_readback: boolean
  csr_selection_config: CsrSelectionConfig
  edge_case_probability: number
}

export interface MulticoreSyncConfig {
  interaction_graphs: ('Ring' | 'Star' | 'AllPairs' | 'RandomConnected')[]
  interaction_slot_ratio: number
  shared_address_ratio: number
  independent_block_len_range: [number, number]
  interaction_block_len_range: [number, number]
  prefer_focused_sequences: boolean
}

export type HartConfig =
  | { kind: 'single' }
  | { kind: 'multi'; hart_count: number; sync: MulticoreSyncConfig }

export interface ReplayConfig {
  testcase_path: string
}

export interface DiffRunnerConfig {
  max_cases: number
  max_reduction_rounds: number
  history_dependent_diff_min_test_instructions: number
}

export interface ExperimentConfig {
  testcase_config: {
    isa_base: IsaBase
    seed: number | null
    mem_size: number
    float_extension: FloatExtension
    unaligned_access_required: boolean | null
    extension_counts: Record<string, number>
    random_config: RandomConfig
    hart_config: HartConfig
  }
  runner: {
    mode?: LegacyRunnerMode | null
    seed: number | null
    replay: ReplayConfig | null
    diff: DiffRunnerConfig | null
    diff_spike: DiffRunnerConfig | null
  }
  reporting: {
    coverage_collection: CoverageMode
    emit_execution_json: boolean
    emit_execution_markdown: boolean
    delete_successful_pass_artifacts: boolean
    delete_successful_run_artifacts: boolean
    dedup: {
      enabled: boolean
      database_path: string | null
    }
  }
  cores: {
    selected: string[]
    concurrency: number
    execution_timeout_seconds: number
  }
}

export interface DiffRunApiConfig {
  testcase_config: ExperimentConfig['testcase_config']
  runner: {
    seed: number | null
    diff: DiffRunnerConfig
  }
  reporting: ExperimentConfig['reporting']
  cores: ExperimentConfig['cores']
}

export interface DiffSpikeTargetsConfig {
  reference_core: string
  selected: string[]
  concurrency: number
  execution_timeout_seconds: number
}

export interface DiffSpikeRunApiConfig {
  testcase_config: ExperimentConfig['testcase_config']
  runner: {
    seed: number | null
    diff_spike: DiffRunnerConfig
  }
  reporting: ExperimentConfig['reporting']
  targets: DiffSpikeTargetsConfig
}

export interface ReplayRuntimeConfig {
  execution_timeout_seconds: number
}

export interface ReplayRunConfig {
  replay: ReplayConfig
  reporting: ExperimentConfig['reporting']
  runtime: ReplayRuntimeConfig
}

export type RunConfigDocument =
  | { kind: 'diff'; config: DiffRunApiConfig }
  | { kind: 'diff-spike'; config: DiffSpikeRunApiConfig }
  | { kind: 'replay'; config: ReplayRunConfig }

export interface RunDraftCollection {
  diff: ExperimentConfig
  'diff-spike': ExperimentConfig
  replay: ReplayRunConfig
}

export interface HealthResponse {
  status: string
  version: string
  queued_jobs: number
  running_jobs: number
  completed_jobs: number
}

export interface ServiceBootstrapResponse {
  version: string
  bind_ip: string
  bind_port: number
  active_bind_ip: string
  active_bind_port: number
  password_required: boolean
  restart_required: boolean
}

export interface ServiceSettingsResponse {
  bind_ip: string
  bind_port: number
  active_bind_ip: string
  active_bind_port: number
  password_enabled: boolean
  restart_required: boolean
}

export interface ConfigRecord {
  id: string
  name: string
  description: string | null
  created_at_ms: number
  updated_at_ms: number
  config: RunConfigDocument
}

export interface ConfigListResponse {
  draft_templates: {
    diff: DiffRunApiConfig
    diff_spike: DiffSpikeRunApiConfig
    replay: ReplayRunConfig
  }
  configs: ConfigRecord[]
}

export interface PluginCapabilitySummary {
  key: string
  label: string
  state: 'enabled' | 'disabled' | 'unsupported'
  supported: boolean
  enabled: boolean
  reason: string
}

export interface PluginsResponse {
  load_error: string | null
  plugins: PluginSummary[]
}

export interface PluginSummary {
  core_id: string
  capabilities: PluginCapabilitySummary[]
  doctor_counts: {
    pass: number
    disabled: number
    unsupported: number
    warn: number
    fail: number
  }
  metadata: {
    rv32: IsaProfileSummary
    rv64: IsaProfileSummary
    program_mem_range: [number, number]
  }
  doctor_report: {
    checks: Array<{
      label: string
      env_var: string | null
      status: 'Pass' | 'Disabled' | 'Unsupported' | 'Warn' | 'Fail'
      value: string
      note: string
    }>
  }
}

export interface IsaProfileSummary {
  supported: boolean
  supports_dual_hart: boolean
  max_hart_count: number
  coverage_modes: CoverageMode[]
  aligned_access: boolean
  unaligned_access: boolean
  max_float_extension: string
  extensions: string[]
}

export interface JobEvent {
  timestamp_ms: number
  stream: 'system' | 'stdout' | 'stderr'
  line: string
}

export interface JobRecord {
  id: string
  kind: string
  status: JobStatus
  created_at_ms: number
  updated_at_ms: number
  started_at_ms: number | null
  finished_at_ms: number | null
  message: string | null
  exit_code: number | null
  request: JsonValue
  events: JobEvent[]
}

export interface JobResultResponse {
  job_id: string
  kind: string
  status: JobStatus
  available: boolean
  overview: JsonValue | null
  sections: ResultSection[]
  execution_reports: ExecutionReportSection[]
  replay_candidates: ReplayCandidate[]
  message: string | null
}

export interface ReplayCandidate {
  id: string
  title: string
  group_id: string | null
}

export interface ResultSection {
  id: string
  title: string
  report_type: string
  stage: string
  data: JsonValue
}

export interface ExecutionReportSection {
  id: string
  title: string
  core_id: string
  isa_base: string
  data: JsonValue
}

export interface ResultHierarchyNode {
  id: string
  title: string
  kind: 'group' | 'section' | 'execution_report'
  children: ResultHierarchyNode[]
  section?: ResultSection
  executionReport?: ExecutionReportSection
  summarySection?: ResultSection
  inlineExecutionReports?: ExecutionReportSection[]
}

export interface HeaderTagSpec {
  key: string
  label: string
  color?: 'default' | 'success' | 'warning' | 'error' | 'blue' | 'cyan' | 'orange' | 'volcano'
}

export interface ExecutionReportStats {
  totalRows: number
  traceableRows: number
  frameworkRows: number
  traceableWriteRows: number
  frameworkWriteRows: number
  traceableExceptionRows: number
  frameworkExceptionRows: number
}

export const csrToggleFields: Array<{
  key: keyof CsrSelectionConfig
  label: string
}> = [
  { key: 'machine_csr_operands_enabled', label: 'Machine CSR' },
  { key: 'supervisor_csr_operands_enabled', label: 'Supervisor CSR' },
  { key: 'hypervisor_csr_operands_enabled', label: 'Hypervisor CSR' },
  { key: 'virtual_supervisor_csr_operands_enabled', label: 'Virtual Supervisor CSR' },
  { key: 'rnmi_csr_operands_enabled', label: 'RNMI CSR' },
  { key: 'floating_csr_operands_enabled', label: 'Floating CSR' },
  { key: 'vector_csr_operands_enabled', label: 'Vector CSR' },
  { key: 'debug_csr_operands_enabled', label: 'Debug CSR' },
]

const DEFAULT_DIFF_CASES = 5
const DEFAULT_DIFF_REDUCTION_ROUNDS = 5
const DEFAULT_TARGET_CONCURRENCY = 30
const DEFAULT_EXTENSION_COUNT = 20
const DEFAULT_RV64_SPIKE_EXTENSIONS = [
  'B',
  'C',
  'D',
  'F',
  'H',
  'I',
  'M',
  'Q',
  'S',
  'Sdext',
  'Sm',
  'Smdbltrp',
  'Smrnmi',
  'Svinval',
  'Zaamo',
  'Zabha',
  'Zacas',
  'Zalasr',
  'Zalrsc',
  'Zawrs',
  'Zba',
  'Zbb',
  'Zbc',
  'Zbkb',
  'Zbkx',
  'Zbs',
  'Zca',
  'Zcb',
  'Zcd',
  'Zcmop',
  'Zcmp',
  'Zcmt',
  'Zfa',
  'Zfbfmin',
  'Zfh',
  'Zfhmin',
  'Zicbom',
  'Zicbop',
  'Zicboz',
  'Zicfilp',
  'Zicfiss',
  'Zicond',
  'Zicsr',
  'Zifencei',
  'Zihintntl',
  'Zihintpause',
  'Zimop',
  'Zkn',
  'Zknd',
  'Zkne',
  'Zknh',
  'Zksed',
  'Zksh',
  'Zvbb',
  'Zvbc',
  'Zvfbfmin',
  'Zvfbfwma',
  'Zvkg',
  'Zvkned',
  'Zvknha',
  'Zvks',
  'Zvksed',
  'Zvksh',
  'Zvl32b',
]

function defaultExtensionCounts() {
  return Object.fromEntries(
    DEFAULT_RV64_SPIKE_EXTENSIONS.map((extension) => [extension, DEFAULT_EXTENSION_COUNT]),
  )
}

export function cloneData<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T
}

export function statusClass(status: JobStatus) {
  return `status-${status}`
}

export function isTerminalStatus(status: JobStatus) {
  return status === 'passed' || status === 'failed' || status === 'cancelled'
}

export function pluginCapabilityTone(state: PluginCapabilitySummary['state']) {
  if (state === 'enabled') return { className: 'success', label: '已启用' }
  if (state === 'disabled') return { className: 'warn', label: '未启用' }
  return { className: 'muted', label: '不支持' }
}

export function pluginOverallTone(plugin: PluginSummary) {
  const enabledCount = plugin.capabilities.filter((item) => item.state === 'enabled').length
  const disabledCount = plugin.capabilities.filter((item) => item.state === 'disabled').length
  if (enabledCount > 0 && disabledCount > 0) {
    return { className: 'warn', label: '部分启用' }
  }
  if (enabledCount > 0) {
    return { className: 'success', label: '已启用' }
  }
  if (disabledCount > 0) {
    return { className: 'muted', label: '未启用' }
  }
  return { className: 'muted', label: '无可用能力' }
}

export function defaultDiffRunnerConfig(): DiffRunnerConfig {
  return {
    max_cases: DEFAULT_DIFF_CASES,
    max_reduction_rounds: DEFAULT_DIFF_REDUCTION_ROUNDS,
    history_dependent_diff_min_test_instructions: 50,
  }
}

export function defaultReplayRuntimeConfig(): ReplayRuntimeConfig {
  return {
    execution_timeout_seconds: 30,
  }
}

export function defaultMulticoreSyncConfig(): MulticoreSyncConfig {
  return {
    interaction_graphs: ['Ring', 'Star', 'AllPairs', 'RandomConnected'],
    interaction_slot_ratio: 0.35,
    shared_address_ratio: 0.7,
    independent_block_len_range: [4, 16],
    interaction_block_len_range: [2, 8],
    prefer_focused_sequences: true,
  }
}

export function defaultDiffSpikeTargetsConfig(): DiffSpikeTargetsConfig {
  const fallback = createFallbackExperiment().cores
  return {
    reference_core: 'spike',
    selected: [],
    concurrency: fallback.concurrency,
    execution_timeout_seconds: fallback.execution_timeout_seconds,
  }
}

export function runKindLabel(kind: RunKind) {
  switch (kind) {
    case 'diff':
      return 'Diff'
    case 'diff-spike':
      return 'Diff Spike'
    case 'replay':
      return 'Replay'
  }
}

export function runKindApiPath(kind: RunKind) {
  switch (kind) {
    case 'diff':
      return '/api/jobs/diff'
    case 'diff-spike':
      return '/api/jobs/diff-spike'
    case 'replay':
      return '/api/jobs/replay'
  }
}

export function jobKindLabel(kind: string) {
  if (kind === 'diff') return 'Diff'
  if (kind === 'diff-spike') return 'Diff Spike'
  if (kind === 'replay') return 'Replay'
  return kind
}

export function createFallbackExperiment(): ExperimentConfig {
  return {
    testcase_config: {
      isa_base: 'Rv64',
      seed: null,
      mem_size: 64,
      float_extension: 'fd',
      unaligned_access_required: false,
      extension_counts: defaultExtensionCounts(),
      random_config: {
        memory_access_config: {
          memory_base_address_range: [0, 0],
          memory_offset_immediate_range: [0, 16],
          memory_base_register_number_range: [8, 12],
        },
        register_operand_config: {
          integer_register_number_range: [13, 20],
          floating_point_register_number_range: [13, 20],
          vector_register_number_range: [13, 20],
        },
        append_fflags_readback: true,
        csr_selection_config: {
          machine_csr_operands_enabled: true,
          supervisor_csr_operands_enabled: false,
          hypervisor_csr_operands_enabled: false,
          virtual_supervisor_csr_operands_enabled: false,
          rnmi_csr_operands_enabled: false,
          floating_csr_operands_enabled: true,
          vector_csr_operands_enabled: false,
          debug_csr_operands_enabled: false,
        },
        edge_case_probability: 0.2,
      },
      hart_config: { kind: 'single' },
    },
    runner: {
      seed: null,
      replay: { testcase_path: '' },
      diff: defaultDiffRunnerConfig(),
      diff_spike: defaultDiffRunnerConfig(),
    },
    reporting: {
      coverage_collection: 'off',
      emit_execution_json: true,
      emit_execution_markdown: true,
      delete_successful_pass_artifacts: true,
      delete_successful_run_artifacts: true,
      dedup: {
        enabled: true,
        database_path: null,
      },
    },
    cores: {
      selected: [],
      concurrency: DEFAULT_TARGET_CONCURRENCY,
      execution_timeout_seconds: 30,
    },
  }
}

export function createFallbackReplayRunConfig(): ReplayRunConfig {
  return {
    replay: {
      testcase_path: '',
    },
    reporting: cloneData(createFallbackExperiment().reporting),
    runtime: defaultReplayRuntimeConfig(),
  }
}

export function normalizeExperiment(
  experiment: ExperimentConfig | null | undefined,
  template?: ExperimentConfig | null,
): ExperimentConfig {
  const next = cloneData(experiment ?? template ?? createFallbackExperiment())
  delete next.runner.mode
  next.testcase_config.extension_counts ||= defaultExtensionCounts()
  next.testcase_config.random_config ||= createFallbackExperiment().testcase_config.random_config
  next.testcase_config.random_config.memory_access_config ||= {
    memory_base_address_range: [0, 0],
    memory_offset_immediate_range: [0, 16],
    memory_base_register_number_range: [8, 12],
  }
  next.testcase_config.random_config.register_operand_config ||= {
    integer_register_number_range: [13, 20],
    floating_point_register_number_range: [13, 20],
    vector_register_number_range: [13, 20],
  }
  next.testcase_config.random_config.csr_selection_config ||= {
    machine_csr_operands_enabled: true,
    supervisor_csr_operands_enabled: false,
    hypervisor_csr_operands_enabled: false,
    virtual_supervisor_csr_operands_enabled: false,
    rnmi_csr_operands_enabled: false,
    floating_csr_operands_enabled: false,
    vector_csr_operands_enabled: false,
    debug_csr_operands_enabled: false,
  }
  next.runner.replay ||= { testcase_path: '' }
  next.runner.diff ||= defaultDiffRunnerConfig()
  next.runner.diff_spike ||= defaultDiffRunnerConfig()
  if (next.testcase_config.unaligned_access_required === null) {
    next.testcase_config.unaligned_access_required = false
  }
  if (next.testcase_config.hart_config.kind !== 'multi') {
    next.testcase_config.hart_config = { kind: 'single' }
  } else {
    next.testcase_config.hart_config.hart_count = Math.min(
      64,
      Math.max(2, Math.trunc(next.testcase_config.hart_config.hart_count || 2)),
    )
    next.testcase_config.hart_config.sync ||= defaultMulticoreSyncConfig()
    next.testcase_config.hart_config.sync.interaction_graphs ||= [
      'Ring',
      'Star',
      'AllPairs',
      'RandomConnected',
    ]
  }
  next.reporting.dedup ||= {
    enabled: true,
    database_path: null,
  }
  next.cores.selected ||= []
  return next
}

export function normalizeReplayRunConfig(
  config: ReplayRunConfig | null | undefined,
  template?: ReplayRunConfig | null,
): ReplayRunConfig {
  const next = cloneData(config ?? template ?? createFallbackReplayRunConfig())
  next.replay ||= { testcase_path: '' }
  next.reporting ||= cloneData(createFallbackExperiment().reporting)
  next.reporting.dedup ||= {
    enabled: true,
    database_path: null,
  }
  next.runtime ||= defaultReplayRuntimeConfig()
  return next
}

export function cleanOptionalText(value: string | null | undefined): string | null {
  const normalized = value?.trim() ?? ''
  return normalized ? normalized : null
}

function cleanStringList(values: string[]): string[] {
  return values.map((value) => value.trim()).filter(Boolean)
}

export function preparedExperiment(experiment: ExperimentConfig): ExperimentConfig {
  const next = normalizeExperiment(experiment)
  delete next.runner.mode
  next.testcase_config.extension_counts = Object.fromEntries(
    Object.entries(next.testcase_config.extension_counts)
      .map(([key, value]) => [key.trim(), value] as const)
      .filter(([key]) => key.length > 0),
  )
  next.cores.selected = cleanStringList(next.cores.selected)
  next.reporting.dedup.database_path = cleanOptionalText(next.reporting.dedup.database_path)
  if (next.testcase_config.hart_config.kind !== 'multi') {
    next.testcase_config.hart_config = { kind: 'single' }
  }
  next.runner.replay = {
    testcase_path: next.runner.replay?.testcase_path.trim() ?? '',
  }
  next.runner.diff ||= defaultDiffRunnerConfig()
  next.runner.diff_spike ||= defaultDiffRunnerConfig()
  return next
}

export function preparedReplayRunConfig(config: ReplayRunConfig): ReplayRunConfig {
  const next = normalizeReplayRunConfig(config)
  next.replay = {
    testcase_path: next.replay?.testcase_path.trim() ?? '',
  }
  next.reporting.dedup.database_path = cleanOptionalText(next.reporting.dedup.database_path)
  return next
}

export function diffRunConfigFromExperiment(experiment: ExperimentConfig): DiffRunApiConfig {
  const next = preparedExperiment(experiment)
  return {
    testcase_config: cloneData(next.testcase_config),
    runner: {
      seed: next.runner.seed ?? null,
      diff: cloneData(next.runner.diff ?? defaultDiffRunnerConfig()),
    },
    reporting: cloneData(next.reporting),
    cores: cloneData(next.cores),
  }
}

export function diffSpikeRunConfigFromExperiment(experiment: ExperimentConfig): DiffSpikeRunApiConfig {
  const next = preparedExperiment(experiment)
  return {
    testcase_config: cloneData(next.testcase_config),
    runner: {
      seed: next.runner.seed ?? null,
      diff_spike: cloneData(next.runner.diff_spike ?? defaultDiffRunnerConfig()),
    },
    reporting: cloneData(next.reporting),
    targets: {
      ...defaultDiffSpikeTargetsConfig(),
      selected: cloneData(next.cores.selected),
      concurrency: next.cores.concurrency,
      execution_timeout_seconds: next.cores.execution_timeout_seconds,
    },
  }
}

export function experimentFromDiffRunConfig(config: DiffRunApiConfig): ExperimentConfig {
  return normalizeExperiment({
    testcase_config: cloneData(config.testcase_config),
    runner: {
      seed: config.runner.seed ?? null,
      replay: { testcase_path: '' },
      diff: cloneData(config.runner.diff),
      diff_spike: defaultDiffRunnerConfig(),
    },
    reporting: cloneData(config.reporting),
    cores: cloneData(config.cores),
  })
}

export function experimentFromDiffSpikeRunConfig(config: DiffSpikeRunApiConfig): ExperimentConfig {
  return normalizeExperiment({
    testcase_config: cloneData(config.testcase_config),
    runner: {
      seed: config.runner.seed ?? null,
      replay: { testcase_path: '' },
      diff: defaultDiffRunnerConfig(),
      diff_spike: cloneData(config.runner.diff_spike),
    },
    reporting: cloneData(config.reporting),
    cores: {
      selected: cloneData(config.targets.selected),
      concurrency: config.targets.concurrency,
      execution_timeout_seconds: config.targets.execution_timeout_seconds,
    },
  })
}

export function createRunDraftCollection(response: ConfigListResponse['draft_templates']): RunDraftCollection {
  return {
    diff: experimentFromDiffRunConfig(response.diff),
    'diff-spike': experimentFromDiffSpikeRunConfig(response.diff_spike),
    replay: normalizeReplayRunConfig(response.replay),
  }
}

export function setRunDraftByKind(
  collection: RunDraftCollection,
  kind: RunKind,
  draft: ExperimentConfig | ReplayRunConfig,
) {
  if (kind === 'replay') {
    collection.replay = draft as ReplayRunConfig
    return
  }
  if (kind === 'diff') {
    collection.diff = draft as ExperimentConfig
    return
  }
  collection['diff-spike'] = draft as ExperimentConfig
}

export function documentToDraft(document: RunConfigDocument): ExperimentConfig | ReplayRunConfig {
  switch (document.kind) {
    case 'diff':
      return experimentFromDiffRunConfig(document.config)
    case 'diff-spike':
      return experimentFromDiffSpikeRunConfig(document.config)
    case 'replay':
      return normalizeReplayRunConfig(document.config)
  }
}

export function draftToDocument(kind: RunKind, draft: ExperimentConfig | ReplayRunConfig): RunConfigDocument {
  if (kind === 'diff') {
    return {
      kind,
      config: diffRunConfigFromExperiment(draft as ExperimentConfig),
    }
  }
  if (kind === 'diff-spike') {
    return {
      kind,
      config: diffSpikeRunConfigFromExperiment(draft as ExperimentConfig),
    }
  }
  return {
    kind,
    config: preparedReplayRunConfig(draft as ReplayRunConfig),
  }
}

export function readCoreId(value: JsonValue) {
  return value?.core_id ?? value?.core ?? value?.implementation ?? '—'
}

export function readCoreList(value: JsonValue): string[] {
  if (Array.isArray(value?.core_ids)) return value.core_ids
  if (Array.isArray(value?.cores)) return value.cores
  if (Array.isArray(value?.implementations)) return value.implementations
  return []
}

export function readCoreSummaryRows(value: JsonValue): JsonValue[] {
  if (Array.isArray(value?.core_summaries)) return value.core_summaries
  if (Array.isArray(value?.core_summary)) return value.core_summary
  if (Array.isArray(value?.implementations_summary)) return value.implementations_summary
  return []
}

export function formatTime(value: number | null | undefined) {
  if (!value) return '—'
  return new Date(value).toLocaleString()
}

export function formatNumber(value: number | null | undefined) {
  if (value === null || value === undefined) return '—'
  return new Intl.NumberFormat().format(value)
}

export function formatHex(value: number | null | undefined) {
  if (value === null || value === undefined) return '—'
  return `0x${value.toString(16)}`
}

function formatNumericHexValue(value: unknown) {
  if (typeof value === 'number') return `0x${value.toString(16)}`
  if (typeof value === 'string') return value
  return String(value ?? '—')
}

export function formatRegisterWrites(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries.map((entry) => `${entry.name}=${formatNumericHexValue(entry.value)}`).join(', ')
}

export function formatMemoryWrites(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries
    .map((entry) => `${formatNumericHexValue(entry.address ?? entry.addr)}=${formatNumericHexValue(entry.value)}`)
    .join(', ')
}

export function formatExceptions(entries: JsonValue[] | null | undefined) {
  if (!entries?.length) return '—'
  return entries.map((entry) => entry.raw ?? entry.name ?? entry.label ?? JSON.stringify(entry)).join(', ')
}

export function simpleFieldEntries(fields: Record<string, JsonValue> | null | undefined) {
  if (!fields || typeof fields !== 'object') return []
  return Object.entries(fields)
}

export function formatStructuredScalar(value: string | number | boolean | null) {
  if (value === null) return '—'
  if (typeof value === 'boolean') return value ? '是' : '否'
  return String(value)
}

export function structuredArrayItemLabel(value: JsonValue, index: number) {
  if (value && typeof value === 'object' && !Array.isArray(value)) {
    const keys = ['title', 'label', 'name', 'core_id', 'core', 'id', 'implementation', 'kind']
    for (const key of keys) {
      const candidate = value[key]
      if (typeof candidate === 'string' && candidate.trim()) {
        return candidate
      }
    }
  }
  return `条目 ${index + 1}`
}

export function humanizeConfigName(input: string) {
  return input
    .split(/[_-]+/)
    .filter(Boolean)
    .map((part) => {
      const upper = part.toUpperCase()
      if (upper === 'RV32' || upper === 'RV64' || upper === 'ISA') return upper
      return part.charAt(0).toUpperCase() + part.slice(1)
    })
    .join(' ')
}

export function humanizePathSegment(segment: string) {
  if (segment.startsWith('pass_')) {
    const number = Number.parseInt(segment.slice(5), 10)
    return Number.isFinite(number) ? `Pass ${number}` : segment
  }
  if (segment === 'observation_probe') {
    return '差异性质判定'
  }
  return humanizeConfigName(segment)
}

export function observationProbeOutcomeLabel(value: JsonValue | null | undefined) {
  const kind = value?.outcome?.kind
  switch (kind) {
    case 'confirmed':
      return '真实差异'
    case 'refuted':
      return '日志差异'
    case 'mismatch_disappeared':
      return '探针敏感差异'
    case 'inconclusive':
      return '待确认差异'
    default:
      return '差异性质判定'
  }
}

export function sectionBaseTitle(reportType: string) {
  switch (reportType) {
    case 'final_diff_summary':
      return 'Final Summary'
    case 'execution_state':
      return 'Execution Summary'
    case 'exception_removal':
      return 'Exception Trigger Filter'
    case 'exception_trigger':
      return 'Exception Trigger Diff'
    case 'exception_cause':
      return 'Exception Cause Diff'
    case 'write_removal':
      return 'Write Removal'
    case 'single_instruction_diff':
      return 'Single-Instruction Diff'
    case 'single_instruction_diff_failure':
      return 'Single-Instruction Diff Failure'
    case 'history_dependent_diff':
      return 'History-Dependent Diff'
    case 'history_dependent_diff_failure':
      return 'History-Dependent Diff Failure'
    case 'observation_probe':
      return 'Difference Classification'
    case 'testcase':
      return 'Testcase'
    case 'generation_summary':
      return 'Generation Summary'
    case 'multicore_sync_experiment_summary':
      return 'Multicore Sync Summary'
    default:
      return humanizeConfigName(reportType)
  }
}

export function sectionDisplayTitle(section: ResultSection) {
  if (section.report_type === 'observation_probe') {
    return observationProbeOutcomeLabel(section.data)
  }
  return sectionBaseTitle(section.report_type)
}

export function isTraceableExecutionRow(row: JsonValue) {
  if (row?.kind === 'traceable') return true
  return row?.trace_slot !== null && row?.trace_slot !== undefined
}

export function rowHasWrites(row: JsonValue) {
  return (row?.register_writes?.length ?? 0) > 0 || (row?.memory_writes?.length ?? 0) > 0
}

export function rowHasExceptions(row: JsonValue) {
  return (row?.exceptions?.length ?? 0) > 0
}

export function executionReportStats(report: ExecutionReportSection): ExecutionReportStats {
  const rows = Array.isArray(report.data.rows) ? report.data.rows : []
  let traceableRows = 0
  let frameworkRows = 0
  let traceableWriteRows = 0
  let frameworkWriteRows = 0
  let traceableExceptionRows = 0
  let frameworkExceptionRows = 0

  for (const row of rows) {
    const traceable = isTraceableExecutionRow(row)
    if (traceable) {
      traceableRows += 1
      if (rowHasWrites(row)) traceableWriteRows += 1
      if (rowHasExceptions(row)) traceableExceptionRows += 1
    } else {
      frameworkRows += 1
      if (rowHasWrites(row)) frameworkWriteRows += 1
      if (rowHasExceptions(row)) frameworkExceptionRows += 1
    }
  }

  return {
    totalRows: rows.length,
    traceableRows,
    frameworkRows,
    traceableWriteRows,
    frameworkWriteRows,
    traceableExceptionRows,
    frameworkExceptionRows,
  }
}

function executionStateBatchRemovedCount(node?: ResultHierarchyNode | null) {
  if (!node) return 0
  let total = 0

  function visit(current: ResultHierarchyNode) {
    if (current.section?.report_type === 'exception_removal') {
      const removed = Number(
        current.section.data.removed_count ?? current.section.data.differences?.length ?? 0,
      )
      if (Number.isFinite(removed)) total += removed
    }
    for (const child of current.children) {
      visit(child)
    }
  }

  for (const child of node.children) {
    visit(child)
  }
  return total
}

export function executionStateHeaderTags(
  section: ResultSection,
  node?: ResultHierarchyNode | null,
): HeaderTagSpec[] {
  const coreIds = readCoreList(section.data)
  const initStatus = String(section.data.initialization?.status ?? 'unknown').toUpperCase()
  const batchRemovedCount = executionStateBatchRemovedCount(node)
  const initColor =
    initStatus === 'PASS' || initStatus === 'VERIFIED'
      ? 'success'
      : initStatus === 'FAIL'
        ? 'error'
        : 'warning'
  const tags: HeaderTagSpec[] = [{ key: 'init-status', label: initStatus, color: initColor }]
  if (section.data.test_instruction_count !== undefined) {
    tags.push({
      key: 'test-instruction-count',
      label: `${section.data.test_instruction_count} 指令`,
      color: 'blue',
    })
  }
  if (coreIds.length) {
    tags.push({
      key: 'core-count',
      label: `${coreIds.length} 核心`,
      color: 'default',
    })
  }
  if (batchRemovedCount > 0) {
    tags.push({
      key: 'exception-batch-removed-count',
      label: `批量移除 ${batchRemovedCount}`,
      color: 'orange',
    })
  }
  return tags
}

export function executionReportHeaderTags(report: ExecutionReportSection): HeaderTagSpec[] {
  const stats = executionReportStats(report)
  return [
    { key: 'isa-base', label: report.isa_base },
    { key: 'traceable-rows', label: `${stats.traceableRows} 行`, color: 'blue' },
    { key: 'traceable-write-rows', label: `${stats.traceableWriteRows} 写`, color: 'cyan' },
    {
      key: 'traceable-exception-rows',
      label: `${stats.traceableExceptionRows} 异常`,
      color: stats.traceableExceptionRows > 0 ? 'orange' : 'default',
    },
  ]
}

export function sectionHeaderTags(section: ResultSection): HeaderTagSpec[] {
  if (section.report_type === 'execution_state') {
    return executionStateHeaderTags(section)
  }
  const tags: HeaderTagSpec[] = []
  if (section.stage) {
    tags.push({ key: 'stage', label: section.stage })
  }
  if (section.data.final_test_instruction_count !== undefined) {
    tags.push({
      key: 'final-test-instruction-count',
      label: `${section.data.final_test_instruction_count} 指令`,
      color: 'blue',
    })
  }
  if (section.data.removed_count !== undefined) {
    tags.push({
      key: 'removed-count',
      label: `移除 ${section.data.removed_count}`,
      color: 'orange',
    })
  }
  if (Array.isArray(section.data.differences)) {
    tags.push({
      key: 'difference-count',
      label: `${section.data.differences.length} 差异`,
      color: 'volcano',
    })
  }
  return tags
}

function collectNodeSummary(node: ResultHierarchyNode) {
  const coreIds = new Set<string>()
  let passCount = 0
  let hasFailures = false

  function visit(current: ResultHierarchyNode) {
    if (current.summarySection) {
      passCount += 1
      for (const coreId of readCoreList(current.summarySection.data)) {
        if (typeof coreId === 'string' && coreId.trim()) {
          coreIds.add(coreId)
        }
      }
      const initStatus = String(current.summarySection.data.initialization?.status ?? '').toUpperCase()
      if (initStatus === 'FAIL') {
        hasFailures = true
      }
    }

    if (current.executionReport?.core_id?.trim()) {
      coreIds.add(current.executionReport.core_id)
      if (executionReportStats(current.executionReport).traceableExceptionRows > 0) {
        hasFailures = true
      }
    }

    for (const report of current.inlineExecutionReports ?? []) {
      if (report.core_id.trim()) {
        coreIds.add(report.core_id)
      }
      if (executionReportStats(report).traceableExceptionRows > 0) {
        hasFailures = true
      }
    }

    for (const child of current.children) {
      visit(child)
    }
  }

  visit(node)

  return {
    passCount,
    coreCount: coreIds.size,
    hasFailures,
  }
}

export function groupHeaderTags(node: ResultHierarchyNode): HeaderTagSpec[] {
  if (node.summarySection) {
    return executionStateHeaderTags(node.summarySection, node)
  }
  const summary = collectNodeSummary(node)
  const tags: HeaderTagSpec[] = []
  if (summary.passCount > 0) {
    tags.push({ key: 'pass-count', label: `${summary.passCount} Pass`, color: 'blue' })
  }
  if (summary.coreCount > 0) {
    tags.push({ key: 'core-count', label: `${summary.coreCount} 核心`, color: 'default' })
  }
  if (summary.hasFailures) {
    tags.push({ key: 'has-failures', label: '含异常', color: 'orange' })
  }
  return tags
}

export function nodeHeaderTags(node: ResultHierarchyNode): HeaderTagSpec[] {
  if (node.kind === 'group') {
    return groupHeaderTags(node)
  }
  if (node.kind === 'section' && node.section) {
    return sectionHeaderTags(node.section)
  }
  if (node.kind === 'execution_report' && node.executionReport) {
    return executionReportHeaderTags(node.executionReport)
  }
  return []
}

function ensureGroup(
  children: ResultHierarchyNode[],
  part: string,
  prefix: string[],
): ResultHierarchyNode {
  const id = `group:${prefix.join('/')}`
  let node = children.find((child) => child.kind === 'group' && child.id === id)
  if (!node) {
    node = {
      id,
      title: humanizePathSegment(part),
      kind: 'group',
      children: [],
      inlineExecutionReports: [],
    }
    children.push(node)
  }
  return node
}

export function buildResultHierarchy(result: JobResultResponse | null): ResultHierarchyNode[] {
  if (!result) return []
  const root: ResultHierarchyNode[] = []

  function ensureParent(path: string) {
    const parts = path.split('/').filter(Boolean)
    let children = root
    let parentGroup: ResultHierarchyNode | null = null
    const prefix: string[] = []
    for (const part of parts.slice(0, -1)) {
      prefix.push(part)
      const group = ensureGroup(children, part, prefix)
      parentGroup = group
      children = group.children
    }
    return { children, parentGroup }
  }

  for (const section of result.sections) {
    const { children, parentGroup } = ensureParent(section.id)
    if (section.report_type === 'execution_state' && parentGroup) {
      parentGroup.summarySection = section
      continue
    }
    children.push({
      id: `section:${section.id}`,
      title: sectionDisplayTitle(section),
      kind: 'section',
      children: [],
      section,
    })
  }

  for (const report of result.execution_reports) {
    const { children, parentGroup } = ensureParent(report.id)
    if (parentGroup) {
      parentGroup.inlineExecutionReports = [...(parentGroup.inlineExecutionReports ?? []), report]
      continue
    }
    children.push({
      id: `execution:${report.id}`,
      title: report.core_id,
      kind: 'execution_report',
      children: [],
      executionReport: report,
    })
  }

  return sortHierarchyNodes(root)
}

function resultSectionSortRank(reportType: string) {
  switch (reportType) {
    case 'testcase':
      return 0
    case 'exception_removal':
      return 10
    case 'exception_trigger':
      return 11
    case 'exception_cause':
      return 12
    case 'write_removal':
      return 20
    case 'single_instruction_diff':
      return 30
    case 'single_instruction_diff_failure':
      return 31
    case 'history_dependent_diff':
      return 40
    case 'history_dependent_diff_failure':
      return 41
    case 'observation_probe':
      return 50
    default:
      return 100
  }
}

function lastGroupSegment(node: ResultHierarchyNode) {
  if (node.kind !== 'group') return null
  const groupPath = node.id.startsWith('group:') ? node.id.slice('group:'.length) : node.id
  const parts = groupPath.split('/').filter(Boolean)
  return parts.at(-1) ?? null
}

function resultGroupSortRank(node: ResultHierarchyNode) {
  const segment = lastGroupSegment(node)
  if (!segment) return 100
  if (segment.startsWith('pass_')) return -10
  if (segment.startsWith('single_instruction_diff_') || segment.startsWith('single_step_')) {
    return 30
  }
  if (segment.startsWith('history_dependent_diff_') || segment.startsWith('write_history_')) {
    return 40
  }
  if (segment === 'observation_probe' || segment.startsWith('observation_probe_')) {
    return 50
  }
  return 100
}

function hierarchyNodeSortRank(node: ResultHierarchyNode) {
  if (node.kind === 'section' && node.section) {
    return resultSectionSortRank(node.section.report_type)
  }
  if (node.kind === 'group') {
    return resultGroupSortRank(node)
  }
  return 1000
}

function compareExecutionReports(
  left: ExecutionReportSection,
  right: ExecutionReportSection,
  node?: ResultHierarchyNode,
) {
  const coreOrder = new Map(
    readCoreList(node?.summarySection?.data ?? {}).map((coreId, index) => [coreId, index]),
  )
  const leftRank = coreOrder.get(left.core_id) ?? Number.MAX_SAFE_INTEGER
  const rightRank = coreOrder.get(right.core_id) ?? Number.MAX_SAFE_INTEGER
  if (leftRank !== rightRank) return leftRank - rightRank
  return left.core_id.localeCompare(right.core_id, 'zh-CN', { numeric: true })
}

function sortHierarchyNodes(nodes: ResultHierarchyNode[]): ResultHierarchyNode[] {
  return [...nodes]
    .map((node) => {
      const nextNode = {
        ...node,
        children: sortHierarchyNodes(node.children),
      }
      return {
        ...nextNode,
        inlineExecutionReports: [...(node.inlineExecutionReports ?? [])].sort((left, right) =>
          compareExecutionReports(left, right, nextNode),
        ),
      }
    })
    .sort((left, right) => {
      const rankDiff = hierarchyNodeSortRank(left) - hierarchyNodeSortRank(right)
      if (rankDiff !== 0) return rankDiff
      return left.id.localeCompare(right.id, 'zh-CN', { numeric: true })
    })
}
